"""Record the DAC wheel camera with a live preview, pairing every frame with a raw image of the scale.

Saves DIRECTORY/label_<LABEL>_data.npz, so every image in a file belongs to that label. It holds one tuple
(I_wheel(t), t, I_scales(t)) per wheel frame, and nothing else:
    I_wheel   (N, 240, 320)  uint8    the DAC camera's frame
    t         (N,)           float64  when it was captured, Unix time in seconds
    I_scales  (N, h, w, 3)   uint8    the webcam frame captured nearest to t, cut to the box drawn in
                                      calibrate_scale.py, pixels as the webcam delivered them (BGR)

    z = np.load("data/label_0_data.npz")
    for I_wheel, t, I_scales in zip(z["I_wheel"], z["t"], z["I_scales"]): ...

Only the box from calibrate_scale.py is used (draw it, press ENTER, then S): nothing is read off the
display. t is the board's own capture stamp moved onto the laptop's clock by PING round trips before and
after recording (to about +-1 ms); webcam frames are timed by the kernel's capture stamp. A wheel frame
with no webcam image within --max-gap is left out, so every saved tuple is whole.

Recording starts as soon as both cameras are open. SPACE stops and saves; q, Esc, closing the window or
Ctrl-C stops and discards.

    python record.py data --label 0                               # saves data/label_0_data.npz
    python record.py data --label 3 --interval 0.1 --count 500 --overwrite
"""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from auxiliaries.camera import Camera
from auxiliaries.data_gathering import FrameRecorder
from auxiliaries.scale_reader import ScaleCamera, ScaleConfig, Snapshot

WINDOW = "DAC recorder"
SCALE = 2                      # 320 x 240 is small on screen; show it at twice the size
PLACEHOLDER_SHAPE = (240, 320) # shown until the first frame arrives
REFRESH_MS = 15                # preview refresh only; capture runs on the recorder's own thread
FONT = cv2.FONT_HERSHEY_SIMPLEX
INSET_WIDTH = 200              # px of the preview given to the scale image
STALE_S = 0.5                  # a newest scale image older than this means the webcam has stalled
PINGS = 25                     # round trips per clock sync; the shortest is kept
MAX_DRIFT_PPM = 200            # more than this between the clocks means the board reset (crystals: ~10 ppm)


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="directory to save label_<LABEL>_data.npz in (created if missing)")
    parser.add_argument("--label", type=int, required=True, help="the label being recorded")
    parser.add_argument("--interval", type=float, default=0.0, help="seconds between recorded frames (0 = every frame)")
    parser.add_argument("--count", type=int, default=None, help="stop and save automatically after this many frames")
    parser.add_argument("--overwrite", action="store_true", help="replace label_<LABEL>_data.npz if it already exists")
    parser.add_argument("--scale-config", type=Path, default=Path("scale_config.json"),
                        help="the webcam and box, written by calibrate_scale.py")
    parser.add_argument("--max-gap", type=float, default=0.1,
                        help="seconds a webcam image may be from a wheel frame and still be paired with it")
    return parser.parse_args()


@dataclass
class ClockSample:
    """One moment read off both clocks by a PING. The board stamped its reply somewhere inside the round
    trip, so taking the middle of the round trip as that moment is out by at most half of it."""
    host: float   # time.monotonic(), s
    board: float  # the board's clock, s
    rtt: float    # the round trip, s


def syncClock(cam: Camera, pings: int = PINGS) -> ClockSample:
    """The PING with the shortest round trip, the tightest bound on the offset. The camera must be idle."""
    sent, boardUs, received = min((cam.ping() for _ in range(pings)), key=lambda p: p[2] - p[0])
    return ClockSample((sent + received) / 2, boardUs * 1e-6, received - sent)


def boardToHost(boardUs: np.ndarray, before: ClockSample, after: ClockSample | None) -> tuple[np.ndarray, str | None]:
    """The board's capture stamps (us) as time.monotonic() (s), and a warning if they're less accurate
    than usual. The line through a sample either side of the recording takes out the offset and the
    crystals' drift; with only one sample (or if they disagree: the board reset) the offset alone is used."""
    board = boardUs.astype(np.float64) * 1e-6
    if after is not None:
        span = after.board - before.board
        if span > 0 and abs((after.host - before.host) - span) <= MAX_DRIFT_PPM * 1e-6 * span + (before.rtt + after.rtt) / 2:
            rate = (after.host - before.host) / span
            return before.host + rate * (board - before.board), None
        problem = "the board's clock jumped during recording (did it reset?)"
    else:
        problem = "no clock sync after recording"
    return before.host + (board - before.board), f"{problem}: t may drift by ~10 us per second of recording"


def unixOffset() -> float:
    """time.time() - time.monotonic(), with the monotonic clock read either side of the wall clock."""
    first = time.monotonic()
    wall = time.time()
    last = time.monotonic()
    return wall - (first + last) / 2


def latestFrame(recorder: FrameRecorder) -> np.ndarray | None:
    # Read the newest frame from the recorder's buffer instead of calling cam.getFrame() here:
    # the recorder thread owns the camera, and a second reader would steal frames from it.
    buffer = recorder.buffer
    if buffer is None:
        return None
    frames = buffer.frames
    return frames[-1] if len(frames) else None


def drawScale(view: np.ndarray, snapshot: Snapshot | None, error: Exception | None) -> None:
    """The scale image being saved, in the top right corner."""
    width = view.shape[1]
    if error is not None or snapshot is None:
        message = f"scale: {error}" if error else "scale: waiting for webcam"
        cv2.putText(view, message[:60], (8, 52), FONT, 0.5, (0, 0, 255), 2)
        return
    inset = snapshot.image if snapshot.image.ndim == 3 else cv2.cvtColor(snapshot.image, cv2.COLOR_GRAY2BGR)
    inset = cv2.resize(inset, (INSET_WIDTH, max(1, round(inset.shape[0] * INSET_WIDTH / inset.shape[1]))))
    inset = inset[:view.shape[0] // 2]
    view[4:4 + inset.shape[0], width - INSET_WIDTH - 4:width - 4] = inset
    age = time.monotonic() - snapshot.time
    if age > STALE_S:
        cv2.putText(view, f"scale stalled {age:.1f} s", (width - INSET_WIDTH - 4, inset.shape[0] + 26),
                    FONT, 0.65, (0, 0, 255), 2)


def render(frame: np.ndarray | None, count: int, fps: float, elapsed: float, camera: ScaleCamera) -> np.ndarray:
    if frame is None:
        frame = np.zeros(PLACEHOLDER_SHAPE, dtype=np.uint8)
    view = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    view = cv2.resize(view, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
    height = view.shape[0]
    cv2.circle(view, (18, 19), 7, (0, 0, 255), -1)
    cv2.putText(view, f"{count} frames  {elapsed:5.1f} s  {fps:4.1f} fps", (32, 25), FONT, 0.6, (0, 0, 255), 2)
    drawScale(view, camera.latest(), camera.error)
    cv2.putText(view, "SPACE save   Q/Esc discard", (8, height - 12), FONT, 0.55, (0, 255, 0), 2)
    return view


def runPreview(recorder: FrameRecorder, camera: ScaleCamera) -> bool:
    """Show what the DAC sees, live. Returns True to save, False to discard."""
    start = windowStart = time.monotonic()
    windowCount, fps = 0, 0.0
    while True:
        if not recorder.running:  # --count reached, or the capture thread raised (saved, then re-raised)
            return True

        now, count = time.monotonic(), recorder.count
        if now - windowStart >= 1.0:
            fps = (count - windowCount) / (now - windowStart)  # recorded rate, not preview rate
            windowStart, windowCount = now, count

        cv2.imshow(WINDOW, render(latestFrame(recorder), count, fps, now - start, camera))

        ch = chr(cv2.waitKey(REFRESH_MS) & 0xFF).lower()  # no key -> chr(255), which matches nothing
        if ch == " " and count > 0:
            return True
        if ch in ("q", "\x1b") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return False


def stopRecorder(recorder: FrameRecorder) -> Exception | None:
    """Join the capture thread (before the camera closes). A capture error is returned rather than raised,
    so the frames that arrived before it can still be saved."""
    try:
        recorder.stop()
    except Exception as error:
        return error
    return None


def awaitScale(camera: ScaleCamera, until: float, timeout: float = 1.0) -> None:
    """Let the webcam run on past `until` (time.monotonic()), so the last wheel frames have scale images
    after them to pair with too. Gives up after `timeout` s (webcam stalled)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and camera.error is None:
        latest = camera.latest()
        if latest is not None and latest.time >= until:
            return
        time.sleep(0.01)


def pairFrames(recorder: FrameRecorder, camera: ScaleCamera, before: ClockSample, after: ClockSample | None,
               maxGap: float) -> tuple[dict[str, np.ndarray], list[str]]:
    """(I_wheel, t, I_scales) for every wheel frame with a webcam image within maxGap of it, and warnings."""
    wheel, boardUs = recorder.buffer.frames, recorder.buffer.timestampsUs
    frameTimes, warning = boardToHost(boardUs, before, after)
    warnings = [warning] if warning else []
    awaitScale(camera, frameTimes.max() + maxGap)
    times, images = camera.history(since=frameTimes.min() - maxGap)

    if len(times):
        later = np.clip(np.searchsorted(times, frameTimes), 0, len(times) - 1)
        earlier = np.clip(later - 1, 0, len(times) - 1)
        nearest = np.where(np.abs(times[later] - frameTimes) < np.abs(times[earlier] - frameTimes), later, earlier)
        keep = np.abs(times[nearest] - frameTimes) <= maxGap
    else:
        nearest, keep = np.zeros(len(frameTimes), dtype=np.int64), np.zeros(len(frameTimes), dtype=bool)
    if not keep.all():
        warnings.append(f"{int((~keep).sum())} of {len(keep)} wheel frames left out: no webcam image within {maxGap:g} s")
    if not camera.stamped:
        warnings.append("the webcam gave no capture stamps: scale images are timed when read, a frame or two late")

    if keep.any():
        scales = np.stack([images[i] for i in nearest[keep]])
    else:
        _, _, w, h = camera.config.roi
        scales = np.zeros((0, h, w, 3), dtype=np.uint8)
    return {"I_wheel": wheel[keep], "t": frameTimes[keep] + unixOffset(), "I_scales": scales}, warnings


def saveNpz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Written to a temporary file first, then moved into place, so the file is never left half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as f:
        np.savez(f, **arrays)
    os.replace(temporary, path)


def main() -> None:
    args = parseArgs()
    if not args.scale_config.exists():
        raise SystemExit(f"no webcam box at {args.scale_config}: run calibrate_scale.py, draw the box, press ENTER, then S")
    path = args.directory / f"label_{args.label}_data.npz"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowTitle(WINDOW, f"{WINDOW} -> {path}  (label {args.label})")
    try:
        with Camera() as cam, ScaleCamera(ScaleConfig.load(args.scale_config)) as camera:
            recorder = FrameRecorder(cam, directory=args.directory)
            recorder.begin(args.label, overwrite=args.overwrite, path=path)
            before = syncClock(cam)  # the camera is still idle: the recorder hasn't started
            recorder.start(interval=args.interval, count=args.count)

            save = False
            try:
                save = runPreview(recorder, camera)
            except KeyboardInterrupt:
                pass
            finally:
                captureError = stopRecorder(recorder)

            if save and recorder.count:
                try:
                    after = syncClock(cam)
                except Exception:  # e.g. the board was unplugged, which is also what stopped capture
                    after = None
                arrays, warnings = pairFrames(recorder, camera, before, after, args.max_gap)
                saveNpz(path, arrays)
                print(f"saved {len(arrays['t'])} (I_wheel, t, I_scales) to {path}")
                for warning in warnings:
                    print(f"  warning: {warning}")
            else:
                print(f"discarded {recorder.count} frames")
            if captureError is not None:
                raise captureError
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()