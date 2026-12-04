"""Packet-serial driver for a BasicMicro RoboClaw on a skid-steer robot (one channel per side).

Only what driving needs: signed duty with an acceleration ramp, a serial watchdog that stops the
motors if the host goes quiet, and battery / current telemetry.

Protocol (RoboClaw user manual, packet serial): [address, command, data..., CRC16]. Multi-byte
fields are big-endian. CRC16-CCITT (poly 0x1021, init 0) covers every byte before it. Writes are
acknowledged with 0xFF; read replies end with a CRC over address + command + reply bytes.
"""
from __future__ import annotations

import contextlib
import errno
import struct
import termios
import warnings
from pathlib import Path

import serial
from serial.tools import list_ports

DUTY_MAX = 32767       # +-100 % duty
ACCEL_MAX = 655359     # duty counts per second; 655359 = -100 % to +100 % in 100 ms
ESPRESSIF_VID = 0x303A # the DAC camera's ESP32-S3; never probed
SERIAL_BY_ID = Path("/dev/serial/by-id")  # udev's stable names, re-pointed when a device re-enumerates

# Command 90 status bits (manual, firmware 4.1.34: 4-byte reply). "error"s and faults latch and stop the
# motors until the RoboClaw is reset; "warning"s are acted on automatically and clear by themselves.
STATUS_BITS = {
    0x000001: "E-stop", 0x000002: "temperature error", 0x000004: "temperature 2 error",
    0x000008: "main voltage high error", 0x000010: "logic voltage high error", 0x000020: "logic voltage low error",
    0x000040: "M1 driver fault", 0x000080: "M2 driver fault", 0x000100: "M1 speed error", 0x000200: "M2 speed error",
    0x000400: "M1 position error", 0x000800: "M2 position error", 0x001000: "M1 current error",
    0x002000: "M2 current error", 0x010000: "M1 over-current warning", 0x020000: "M2 over-current warning",
    0x040000: "main voltage high warning", 0x080000: "main voltage low warning", 0x100000: "temperature warning",
    0x200000: "temperature 2 warning", 0x400000: "S4 triggered", 0x800000: "S5 triggered",
    0x01000000: "speed error limit warning", 0x02000000: "position error limit warning"}
# Older firmware replies with 2 bytes in a different layout
LEGACY_STATUS_BITS = {
    0x0001: "M1 over-current warning", 0x0002: "M2 over-current warning", 0x0004: "E-stop",
    0x0008: "temperature error", 0x0010: "temperature 2 error", 0x0020: "main voltage high error",
    0x0040: "logic voltage high error", 0x0080: "logic voltage low error", 0x0100: "M1 driver fault",
    0x0200: "M2 driver fault", 0x0400: "main voltage high warning", 0x0800: "main voltage low warning",
    0x1000: "temperature warning", 0x2000: "temperature 2 warning", 0x4000: "M1 home", 0x8000: "M2 home"}


class RoboClawError(IOError):
    pass


def crc16(data: bytes, crc: int = 0) -> int:
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = (crc << 1) ^ 0x1021 if crc & 0x8000 else crc << 1
        crc &= 0xFFFF
    return crc


class RoboClaw:
    def __init__(self, port: str | None = None, baud: int = 38400, address: int = 0x80, swapSides: bool = False,
                 invertLeft: bool = False, invertRight: bool = False, rampTime: float = 0.3,
                 watchdog: float = 0.5, timeout: float = 0.05, retries: int = 3):
        """port: None finds it (see findPort); else /dev/ttyACM* over USB (baud ignored) or a UART such
        as /dev/ttyTHS2 or a USB-serial adapter's /dev/ttyUSB* (baud must match the RoboClaw's setting).
        swapSides: M1 drives the right side instead of the left. rampTime: seconds for a 0 -> 100 % duty
        change. watchdog: the controller stops both motors if no packet arrives for this long (0.1 s steps)."""
        self.port, self.baud, self.address = port, baud, address
        self.swapSides, self.invertLeft, self.invertRight = swapSides, invertLeft, invertRight
        self.accel = min(ACCEL_MAX, max(1, round(DUTY_MAX / rampTime)))
        self.watchdog, self.timeout, self.retries = watchdog, timeout, retries
        self.version = ""
        self._serial: serial.Serial | None = None
        self._oldWatchdog: int | None = None
        self._statusSize: int | None = None  # 4 or 2 bytes, found on first readStatus()
        self._stablePort: str | None = None  # what reconnects open: the by-id link if there is one
        self._linkLost = False               # the port died under us; the next command tries to reconnect

    def __enter__(self) -> RoboClaw:
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def open(self) -> None:
        if self.port is None:
            self.port = findPort(self.baud, self.address)
        self._stablePort = _stablePath(self.port)
        self._connect(self.port, report=True)
        try:
            self._oldWatchdog = self._read(15, 1)[0]
            self._write(14, self._watchdogByte())
        except RoboClawError:
            self._oldWatchdog = None
            warnings.warn("RoboClaw rejected the serial timeout (commands 14/15, firmware too old?): "
                          "the motors will NOT stop by themselves if this program dies")
        self.stop()

    def close(self) -> None:
        if self._linkLost:
            with contextlib.suppress(RoboClawError):
                self._reconnect()  # one last try, so the stop and watchdog restore below get through
        if self._serial is None:
            if self._linkLost:
                self._linkLost = False
                warnings.warn(f"RoboClaw link lost: stop not sent. Its {self.watchdog} s serial timeout "
                              "stops the motors if the board is still powered")
            return
        try:
            self.stop()
            if self._oldWatchdog is not None:
                self._write(14, bytes([self._oldWatchdog]))  # leave the controller as we found it
        finally:
            self._serial.close()
            self._serial = None

    def drive(self, left: float, right: float) -> None:
        """Signed duty per side in [-1, 1], ramped at self.accel."""
        left, right = -left if self.invertLeft else left, -right if self.invertRight else right
        m1, m2 = (right, left) if self.swapSides else (left, right)
        self._write(54, struct.pack(">hIhI", self._duty(m1), self.accel, self._duty(m2), self.accel))

    def stop(self) -> None:
        """Zero duty at the fastest ramp the controller allows, ignoring rampTime."""
        self._write(54, struct.pack(">hIhI", 0, ACCEL_MAX, 0, ACCEL_MAX))

    def batteryVoltage(self) -> float:
        return struct.unpack(">H", self._read(24, 2))[0] / 10  # reported in 0.1 V

    def currents(self) -> tuple[float, float]:
        """Motor currents (left, right) in amps."""
        m1, m2 = (c / 100 for c in struct.unpack(">hh", self._read(49, 4)))  # reported in 10 mA
        return (m2, m1) if self.swapSides else (m1, m2)

    def readStatus(self) -> list[str]:
        """Active errors and warnings (command 90), with M1/M2 named left/right."""
        for size in (self._statusSize,) if self._statusSize else (4, 2):
            try:
                flags = int.from_bytes(self._read(90, size), "big")  # the CRC only checks out at the true size
            except RoboClawError:
                continue
            self._statusSize = size
            table = STATUS_BITS if size == 4 else LEGACY_STATUS_BITS
            left, right = ("M2", "M1") if self.swapSides else ("M1", "M2")
            names = [name.replace(left, "left").replace(right, "right") for bit, name in table.items() if flags & bit]
            unknown = flags & ~sum(table)
            return names + ([f"unknown status bits {unknown:#x}"] if unknown else [])
        raise RoboClawError("no valid reply from RoboClaw to command 90")

    @staticmethod
    def _duty(value: float) -> int:
        return round(max(-1.0, min(1.0, value)) * DUTY_MAX)

    def _watchdogByte(self) -> bytes:
        return bytes([min(255, max(1, round(self.watchdog * 10)))])  # command 14 takes 0.1 s units

    def _connect(self, path: str, report: bool = False) -> None:
        """Open path and check a RoboClaw answers (command 21). report adds the list of serial ports to errors."""
        try:
            self._serial = serial.Serial(path, self.baud, timeout=self.timeout)
        except serial.SerialException as e:
            if not Path(path).exists():
                reason = "no such device"
            elif e.errno == errno.EACCES:
                reason = "permission denied (join the uucp group on Arch, dialout on Ubuntu, then log in again)"
            else:
                reason = str(e)
            raise RoboClawError(f"cannot open RoboClaw port {path}: {reason}"
                                + (f"\n{portReport()}" if report else "")) from e
        try:
            self.version = self._read(21, None).rstrip(b"\x00").strip().decode(errors="replace")
        except RoboClawError:
            if self._serial is not None:
                self._serial.close()
                self._serial = None
            raise

    def _reconnect(self) -> None:
        """Reopen after a lost link. A USB RoboClaw that reset (e.g. a brownout) comes back under a new
        /dev/ttyACM* name, so this opens the by-id link, which udev re-points at the new node."""
        if not Path(self._stablePort).exists():
            raise RoboClawError("RoboClaw link lost; waiting for the board to come back")
        self._connect(self._stablePort)
        self.port = str(Path(self._stablePort).resolve())  # the tty it came back as, for messages
        self._linkLost = False
        if self._oldWatchdog is not None:
            self._write(14, self._watchdogByte())  # a board that reset has forgotten it
        self.stop()

    def _dropLink(self) -> None:
        """The port is dead (USB device gone): close it so the next command reconnects instead of retrying it."""
        if self._serial is not None:
            with contextlib.suppress(Exception):
                self._serial.close()
        self._serial, self._linkLost = None, True

    def _port(self) -> serial.Serial:
        if self._serial is None:
            if not self._linkLost:
                raise RoboClawError("RoboClaw is not open")
            self._reconnect()
        return self._serial

    def _write(self, command: int, data: bytes = b"") -> None:
        port = self._port()
        packet = bytes([self.address, command]) + data
        packet += crc16(packet).to_bytes(2, "big")
        try:
            for _ in range(self.retries):
                port.reset_input_buffer()  # drop late bytes from a timed-out attempt so replies stay in sync
                port.write(packet)
                if port.read(1) == b"\xff":
                    return
        except (serial.SerialException, termios.error) as e:  # tcflush raises a bare termios.error on a lost USB device
            self._dropLink()
            raise RoboClawError(f"RoboClaw link lost on {self.port}: {e}") from e
        raise RoboClawError(f"RoboClaw did not acknowledge command {command}")

    def _read(self, command: int, size: int | None) -> bytes:
        """size=None reads a null-terminated string (at most 48 bytes), as command 21 returns."""
        port = self._port()
        header = bytes([self.address, command])
        try:
            for _ in range(self.retries):
                port.reset_input_buffer()
                port.write(header)  # read commands carry no CRC from the host
                data = port.read_until(b"\x00", 48) if size is None else port.read(size)
                complete = data.endswith(b"\x00") if size is None else len(data) == size
                crc = port.read(2) if complete else b""
                if len(crc) == 2 and crc16(header + data) == int.from_bytes(crc, "big"):
                    return data
        except (serial.SerialException, termios.error) as e:
            self._dropLink()
            raise RoboClawError(f"RoboClaw link lost on {self.port}: {e}") from e
        raise RoboClawError(f"no valid reply from RoboClaw to command {command}")


def _stablePath(port: str) -> str:
    """The /dev/serial/by-id link for port (port itself if it already is one), else port unchanged.

    /dev/ttyACM* numbers are handed out in plug-in order, and a device that drops off USB while its node
    is still open comes back under the next free number. The by-id name comes from the USB serial number
    and udev re-points it, so it always leads to the same board. UARTs such as /dev/ttyTHS2 have none."""
    target = Path(port).resolve()
    if SERIAL_BY_ID.is_dir():
        for link in sorted(SERIAL_BY_ID.iterdir()):
            if link.resolve() == target:
                return str(link)
    return port


def _naturalKey(device: str) -> tuple[str, int]:
    stem = device.rstrip("0123456789")  # so ttyS2 sorts before ttyS10
    return stem, int(device[len(stem):] or -1)


def portReport() -> str:
    ports = sorted(list_ports.comports(), key=lambda p: _naturalKey(p.device))
    lines = [f"  {p.device}  {p.description}  (USB {p.vid:04x}:{p.pid:04x})" for p in ports if p.vid is not None]
    lines = lines or ["  no USB serial devices"]
    # Built-in UARTs (the kernel lists ttyS0-31 whether or not the hardware exists): one line, not 32
    other = [p.device for p in ports if p.vid is None]
    if other:
        lines.append(f"  + {len(other)} without a USB device: {other[0]}" + (f" ... {other[-1]}" if len(other) > 1 else ""))
    return "serial ports present:\n" + "\n".join(lines)


def findPort(baud: int = 38400, address: int = 0x80) -> str:
    """First USB serial port (other than an ESP32) that answers a RoboClaw version request (command 21).

    Identifies the controller by its protocol rather than USB IDs, so it also finds one behind a
    USB-serial adapter. Built-in UARTs such as the TX2's /dev/ttyTHS* aren't probed: pass those explicitly."""
    for p in sorted(list_ports.comports(), key=lambda p: p.device):
        if p.vid is not None and p.vid != ESPRESSIF_VID and _answers(p.device, baud, address):
            return p.device
    raise RoboClawError(f"no RoboClaw answered on any USB serial port (address {address:#x}, {baud} baud)\n{portReport()}")


def _answers(device: str, baud: int, address: int) -> bool:
    probe = RoboClaw(device, baud, address, timeout=0.1, retries=2)
    try:
        probe._serial = serial.Serial(device, baud, timeout=0.1)
    except serial.SerialException:
        return False
    try:
        probe._read(21, None)  # only a RoboClaw replies with a CRC-valid version string
        return True
    except RoboClawError:
        return False
    finally:
        if probe._serial is not None:  # a lost link has already closed and cleared it
            probe._serial.close()