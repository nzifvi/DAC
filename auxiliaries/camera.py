"""Frames from the ESP32-S3 / OV5640 DAC firmware over its native USB port.

    from auxiliaries.camera import Camera

    with Camera() as cam:
        img = cam.getFrame()          # (240, 320) uint8 numpy array
        t = cam.lastTimestampUs       # board clock when that frame was captured
        sent, boardUs, received = cam.ping()   # relate the board clock to time.monotonic()

Needs pyserial and numpy.
"""
from __future__ import annotations

import struct
import time
import zlib
from collections import deque

import numpy as np
import serial
from serial.tools import list_ports

_MAGIC = b"CAMF"
_HEADER = struct.Struct("<4sBBHHHIQII")  # magic, type, format, width, height, reserved, seq, t_us, length, crc32
_IMAGE, _REPLY, _LOG = 1, 2, 3
_JPEG, _GRAY, _RGB565 = 0, 1, 2
_MAX_WIDTH, _MAX_HEIGHT, _MAX_TEXT = 2592, 1944, 4096
_ESPRESSIF_VID = 0x303A


class _DamagedFrame(Exception):
    """A frame arrived but failed its CRC check."""


def findPort() -> str:
    """The first USB serial port with Espressif's vendor id (the S3's native USB)."""
    for port in list_ports.comports():
        if port.vid == _ESPRESSIF_VID:
            return port.device
    raise RuntimeError("No ESP32-S3 found on USB (vendor id 0x303A). Pass the port explicitly, "
                       "and check the cable is in the native USB socket.")


def _plausible(ptype: int, fmt: int, width: int, height: int, length: int) -> bool:
    if ptype == _IMAGE:
        if fmt not in (_JPEG, _GRAY, _RGB565) or not (0 < width <= _MAX_WIDTH and 0 < height <= _MAX_HEIGHT):
            return False
        if fmt == _GRAY:
            return length == width * height
        if fmt == _RGB565:
            return length == 2 * width * height
        return 0 < length <= width * height
    if ptype in (_REPLY, _LOG):
        return width == 0 and height == 0 and length <= _MAX_TEXT
    return False


class Camera:
    """One frame per getFrame() call, requested from the board on demand."""

    def __init__(self, port: str | None = None, timeout: float = 2.0, retries: int = 3):
        self.port = port or findPort()
        self.timeout = timeout          # seconds to wait for one frame
        self.retries = retries          # requests per getFrame() before giving up
        self.lastTimestampUs: int | None = None
        self.lastSeq: int | None = None
        self.logs: deque[str] = deque(maxlen=100)   # the board's log lines, newest last
        # pyserial's default asserts DTR and RTS together. Leave it: on the S3's native USB,
        # RTS asserted with DTR released resets the chip.
        self._serial = serial.Serial(self.port, timeout=0.05)
        self._buffer = bytearray()
        try:
            # The board may already hold stray bytes of a half-received line, so the first
            # command would arrive glued to them ("C" + "STREAM 0" -> "CSTREAM 0"). A newline
            # ends that partial line; whatever the board replies to it is skipped below.
            self._serial.write(b"\n")
            self._command("STREAM 0", expect="OK STREAM")   # stop a stream left running
        except Exception:
            self._serial.close()
            raise

    def getFrame(self) -> np.ndarray:
        """Request the newest frame and return it as a (height, width) uint8 array."""
        for _ in range(self.retries):
            self._discardPending()
            self._send("CAP")
            deadline = time.monotonic() + self.timeout
            try:
                while True:
                    ptype, fmt, width, height, seq, tUs, payload = self._readPacket(deadline)
                    if ptype == _IMAGE:
                        if fmt != _GRAY:
                            raise ValueError(f"expected a greyscale frame, got format {fmt}")
                        self.lastSeq, self.lastTimestampUs = seq, tUs
                        return np.frombuffer(payload, dtype=np.uint8).reshape(height, width)
                    if ptype == _REPLY and payload.startswith((b"ERR capture", b"ERR camera")):
                        raise RuntimeError(f"board: {payload.decode(errors='replace')}")
            except (TimeoutError, _DamagedFrame):
                continue   # the frame was lost or damaged in transit: ask again
        raise TimeoutError(f"no frame from {self.port} after {self.retries} requests")

    def ping(self) -> tuple[float, int, float]:
        self._discardPending()
        sent = time.monotonic()
        self._send("PING")
        deadline = sent + self.timeout
        while True:
            try:
                ptype, *_, tUs, payload = self._readPacket(deadline)
            except _DamagedFrame:
                continue
            except TimeoutError:
                raise TimeoutError(f"no reply to 'PING' from {self.port}") from None
            if ptype == _REPLY and payload.startswith(b"OK PONG"):
                return sent, tUs, time.monotonic()

    def close(self) -> None:
        if self._serial.is_open:
            self._serial.close()

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _send(self, line: str) -> None:
        self._serial.write((line + "\n").encode("ascii"))

    def _command(self, line: str, expect: str) -> str:
        """Send one command and return the reply that starts with `expect`.
        Other replies (to stray input sent before this one) are skipped."""
        self._discardPending()
        self._send(line)
        deadline = time.monotonic() + self.timeout
        last = None
        while True:
            try:
                ptype, *_, payload = self._readPacket(deadline)
            except _DamagedFrame:
                continue   # a frame from a running stream; only the reply matters here
            except TimeoutError:
                seen = f" (last reply: {last!r})" if last else ""
                raise TimeoutError(f"no reply to {line!r} from {self.port}{seen}") from None
            if ptype == _REPLY:
                last = payload.decode(errors="replace")
                if last.startswith(expect):
                    return last

    def _discardPending(self) -> None:
        self._serial.reset_input_buffer()
        self._buffer.clear()

    def _readPacket(self, deadline: float) -> tuple:
        """The next valid packet, skipping junk. LOG packets go to self.logs.
        Raises _DamagedFrame when a frame fails its CRC, so getFrame() can ask again at once."""
        while True:
            packet = self._parse()
            if packet is not None:
                if packet[0] == _LOG:
                    self.logs.append(packet[-1].decode(errors="replace").strip())
                    continue
                return packet
            if time.monotonic() > deadline:
                raise TimeoutError
            self._buffer += self._serial.read(max(1, self._serial.in_waiting))

    def _parse(self) -> tuple | None:
        buf = self._buffer
        while True:
            start = buf.find(_MAGIC)
            if start < 0:
                del buf[:max(0, len(buf) - len(_MAGIC) + 1)]   # keep a possible partial magic
                return None
            del buf[:start]
            if len(buf) < _HEADER.size:
                return None
            _, ptype, fmt, width, height, _, seq, tUs, length, crc = _HEADER.unpack_from(buf)
            if not _plausible(ptype, fmt, width, height, length):
                del buf[:1]   # "CAMF" inside junk: look further on
                continue
            end = _HEADER.size + length
            if len(buf) < end:
                return None
            payload = bytearray(buf[_HEADER.size:end])
            if zlib.crc32(payload) != crc:
                del buf[:1]   # damaged packet: resynchronise on the next magic
                if ptype == _IMAGE:
                    raise _DamagedFrame
                continue
            del buf[:end]
            return ptype, fmt, width, height, seq, tUs, payload