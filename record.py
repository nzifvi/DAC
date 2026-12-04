"""Record DAC camera frames with a live preview, pairing each frame with the scale's reading.

A webcam watches the scale's display (set it up once with calibrate_scale.py). Each DAC frame is
timed on the laptop's clock as it reaches the recorder, and gets the readable scale reading nearest
to it in time. Recording starts as soon as both cameras are open. SPACE stops and saves to PATH;
q, Esc, closing the window or Ctrl-C stops and discards.

Saved alongside the recorder's own arrays in the .npz (N frames, M scale readings, K of them used):
    weight              (N,)  float32  scale reading for each frame, NaN if none within --max-gap
    weight_gap_s        (N,)  float32  reading time (after --scale-delay) - frame time, in seconds
    weight_steady       (N,)  bool     every reading within --max-gap either side agrees: the display
                                       wasn't changing around the frame (filter on this for clean labels)
    weight_reading      (N,)  int32    index into the scale_* arrays, -1 if none
    frame_time_s        (N,)  float64  frame arrival, seconds after recording started
    scale_time_s        (M,)  float64  when each reading was timestamped, same clock, before the delay
    scale_value         (M,)  float32  the reading (NaN if the display couldn't be read)
    scale_text          (M,)  str      what was read off the display
    scale_crop          (K, h, w) uint8  the display as the webcam saw it, for each reading a frame uses
    scale_crop_reading  (K,)  int32    which reading each crop belongs to
    scale_delay_s, scale_units, scale_config   the delay used, units, and the calibration (JSON)

To re-pair later with another delay or gap, without recording again:
    from auxiliaries.scale_reader import pairReadings
    index, gap = pairReadings(z["frame_time_s"], z["scale_time_s"] - delay, z["scale_value"], maxGap)

    python record.py data/wheel_run01.npz --label 3
    python record.py data/wheel_run01 --label 3 --interval 0.1 --count 500 --overwrite
"""
from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from auxiliaries.camera import Camera
from auxiliaries.data_gathering import FrameRecorder
from auxiliaries.scale_reader import Reading, ScaleConfig, ScaleReader, pairReadings, steadyAround

WINDOW = "DAC recorder"
SCALE = 2                      # 320 x 240 is small on screen; show it at twice the size
PLACEHOLDER_SHAPE = (240, 320) # shown until the first frame arrives
REFRESH_MS = 15                # preview refresh only; capture runs on the recorder's own thread
FONT = cv2.FONT_HERSHEY_SIMPLEX
INSET_WIDTH = 200              # px of the preview given to the scale's display
STALE_S = 0.5                  # a newest reading older than this means the webcam has stalled


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="file to save to (.npz is appended if missing)")
    parser.add_argument("--label", type=int, required=True, help="integer label stored in the file")
    parser.add_argument("--interval", type=float, default=0.0, help="seconds between recorded frames (0 = every frame)")
    parser.add_argument("--count", type=int, default=None, help="stop and save automatically after this many frames")
    parser.add_argument("--overwrite", action="store_true", help="replace PATH if it already exists")
    scale = parser.add_argument_group("scale")
    scale.add_argument("--scale-config", type=Path, default=Path("scale_config.json"),
                       help="calibration written by calibrate_scale.py")
    scale.add_argument("--max-gap", type=float, default=0.2,
                       help="seconds a reading may be from a frame and still be paired with it; also the "
                            "window either side of a frame that must show one value for weight_steady")
    scale.add_argument("--scale-delay", type=float, default=0.0,
                       help="seconds the webcam's timestamps lag the DAC frames' for the same moment "
                            "(subtracted from reading times before pairing; 0 if unknown)")
    return parser.parse_args()


class FrameClock:
    """Laptop-clock time at which each recorded frame reached the recorder, found by polling its
    count every millisecond. The scale readings are timed on the same clock (time.monotonic())."""

    def __init__(self, recorder: FrameRecorder, period: float = 0.001):
        self.recorder, self.period = recorder, period
        self.times: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="frame clock", daemon=True)

    def start(self) -> FrameClock:
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            self._catchUp(self.recorder.count)
            time.sleep(self.period)

    def _catchUp(self, count: int) -> None:
        if count > len(self.times):  # frames arriving between two polls share the later time
            self.times.extend([time.monotonic()] * (count - len(self.times)))

    def finish(self, count: int) -> np.ndarray:
        """Stop polling; times for the first `count` frames (the number the recorder kept)."""
        self._stop.set()
        self._thread.join()
        self._catchUp(count)
        return np.array(self.times[:count], dtype=np.float64)


def latestFrame(recorder: FrameRecorder) -> np.ndarray | None:
    # Read the newest frame from the recorder's buffer instead of calling cam.getFrame() here:
    # the recorder thread owns the camera, and a second reader would steal frames from it and
    # pair them with the wrong lastTimestampUs.
    buffer = recorder.buffer
    if buffer is None:
        return None
    frames = buffer.frames
    return frames[-1] if len(frames) else None


def drawScale(view: np.ndarray, reading: Reading | None, units: str, error: Exception | None) -> None:
    """The scale's display (as the webcam sees it) in the top right corner, with what was read."""
    width = view.shape[1]
    if error is not None or reading is None:
        message = f"scale: {error}" if error else "scale: waiting for webcam"
        cv2.putText(view, message[:60], (8, 52), FONT, 0.5, (0, 0, 255), 2)
        return
    crop = cv2.cvtColor(reading.crop, cv2.COLOR_GRAY2BGR)
    crop = cv2.resize(crop, (INSET_WIDTH, max(1, round(crop.shape[0] * INSET_WIDTH / crop.shape[1]))))
    crop = crop[:view.shape[0] // 2]
    view[4:4 + crop.shape[0], width - INSET_WIDTH - 4:width - 4] = crop
    age = time.monotonic() - reading.time
    if age > STALE_S:
        text, colour = f"scale stalled {age:.1f} s", (0, 0, 255)
    elif math.isfinite(reading.value):
        text, colour = f"{reading.text} {units}", (0, 255, 0)
    else:
        text, colour = f"{reading.text!r} unreadable", (0, 165, 255)
    cv2.putText(view, text, (width - INSET_WIDTH - 4, crop.shape[0] + 26), FONT, 0.65, colour, 2)


def render(frame: np.ndarray | None, count: int, fps: float, elapsed: float, scale: ScaleReader) -> np.ndarray:
    if frame is None:
        frame = np.zeros(PLACEHOLDER_SHAPE, dtype=np.uint8)
    view = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    view = cv2.resize(view, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
    height = view.shape[0]
    cv2.circle(view, (18, 19), 7, (0, 0, 255), -1)
    cv2.putText(view, f"{count} frames  {elapsed:5.1f} s  {fps:4.1f} fps", (32, 25), FONT, 0.6, (0, 0, 255), 2)
    drawScale(view, scale.latest(), scale.config.units, scale.error)
    cv2.putText(view, "SPACE save   Q/Esc discard", (8, height - 12), FONT, 0.55, (0, 255, 0), 2)
    return view


def runPreview(recorder: FrameRecorder, scale: ScaleReader) -> bool:
    """Show the recording live. Returns True to save, False to discard."""
    start = windowStart = time.monotonic()
    windowCount, fps = 0, 0.0
    while True:
        if not recorder.running:  # --count reached, or the capture thread raised (stop() re-raises it)
            return True

        now, count = time.monotonic(), recorder.count
        if now - windowStart >= 1.0:
            fps = (count - windowCount) / (now - windowStart)  # recorded rate, not preview rate
            windowStart, windowCount = now, count

        cv2.imshow(WINDOW, render(latestFrame(recorder), count, fps, now - start, scale))

        ch = chr(cv2.waitKey(REFRESH_MS) & 0xFF).lower()  # no key -> chr(255), which matches nothing
        if ch == " " and count > 0:
            return True
        if ch in ("q", "\x1b") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return False


def weightArrays(frameTimes: np.ndarray, scale: ScaleReader, start: float, maxGap: float,
                 delay: float) -> dict[str, np.ndarray]:
    """Pair every frame with the nearest readable scale reading and gather what to save. Every reading
    taken during the recording is kept (time, value, text); display crops only for those a frame uses."""
    times, values, texts, crops = scale.history(since=start - maxGap)
    onFrameClock = times - delay  # the webcam's readings moved onto the DAC frames' timeline
    index, gap = pairReadings(frameTimes, onFrameClock, values, maxGap)
    steady = steadyAround(frameTimes, onFrameClock, values, maxGap)
    used = np.unique(index[index >= 0]).astype(np.int32)
    paired = index >= 0
    weight = np.full(len(frameTimes), np.nan, dtype=np.float32)
    weight[paired] = values[index[paired]]
    if used.size:
        scaleCrops = np.stack([crops[i] for i in used])
    else:
        _, _, w, h = scale.config.roi
        scaleCrops = np.zeros((0, h + 2 * scale.config.pad, w + 2 * scale.config.pad), dtype=np.uint8)
    return {
        "weight": weight,
        "weight_gap_s": gap.astype(np.float32),
        "weight_steady": steady & paired,
        "weight_reading": index.astype(np.int32),
        "frame_time_s": frameTimes - start,
        "scale_time_s": times - start,
        "scale_value": values,
        "scale_text": texts,
        "scale_crop": scaleCrops,
        "scale_crop_reading": used,
        "scale_delay_s": np.array(delay),
        "scale_units": np.array(scale.config.units),
        "scale_config": np.array(json.dumps(asdict(scale.config))),
    }


def addToNpz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Add arrays to an existing .npz, keeping its compression; written to a temporary file first so
    the recording is never left half-written."""
    with zipfile.ZipFile(path) as archive:
        compressed = any(info.compress_type == zipfile.ZIP_DEFLATED for info in archive.infolist())
    with np.load(path, allow_pickle=True) as existing:
        data = {key: existing[key] for key in existing.files}
    clash = sorted(data.keys() & arrays.keys())
    if clash:
        print(f"warning: replacing {', '.join(clash)} already in {path}")
    data.update(arrays)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as f:
        (np.savez_compressed if compressed else np.savez)(f, **data)
    os.replace(temporary, path)


def summary(arrays: dict[str, np.ndarray], frames: int) -> str:
    weight, gap, units = arrays["weight"], arrays["weight_gap_s"], str(arrays["scale_units"])
    paired = np.isfinite(weight)
    lines = [f"  {paired.sum()} of {frames} frames paired with a scale reading"]
    if paired.any():
        lines.append(f"  weights {np.nanmin(weight):g} to {np.nanmax(weight):g} {units}; "
                     f"|gap| median {1e3 * np.median(np.abs(gap[paired])):.0f} ms, max {1e3 * np.abs(gap[paired]).max():.0f} ms")
        changing = int((paired & ~arrays["weight_steady"]).sum())
        lines.append(f"  {changing} paired frames were taken while the display was changing (weight_steady False)")
    total, unread = len(arrays["scale_value"]), int(np.sum(~np.isfinite(arrays["scale_value"])))
    if total:
        lines.append(f"  {unread} of {total} webcam frames of the scale unreadable ({unread / total:.0%})")
    if frames and not paired.all():
        lines.append(f"  {frames - paired.sum()} frames have no reading within the max gap: weight is NaN")
    return "\n".join(lines)


def main() -> None:
    args = parseArgs()
    if not args.scale_config.exists():
        raise SystemExit(f"no scale calibration at {args.scale_config}: run calibrate_scale.py first")
    scaleConfig = ScaleConfig.load(args.scale_config)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowTitle(WINDOW, f"{WINDOW} -> {args.path}  (label {args.label})")
    try:
        with Camera() as cam, ScaleReader(scaleConfig) as scale:
            recorder = FrameRecorder(cam, directory=args.path.parent)  # avoids creating a stray ./data
            recorder.begin(args.label, overwrite=args.overwrite, path=args.path)
            start = time.monotonic()
            recorder.start(interval=args.interval, count=args.count)
            clock = FrameClock(recorder).start()

            save = False
            try:
                save = runPreview(recorder, scale)
            except KeyboardInterrupt:
                pass
            finally:
                # Join the capture thread before the camera closes; re-raises any capture error.
                count = recorder.stop()
                frameTimes = clock.finish(count)
                if save:
                    path = Path(recorder.save())
                    arrays = weightArrays(frameTimes, scale, start, args.max_gap, args.scale_delay)
                    addToNpz(path, arrays)
                    report = summary(arrays, count)
                    print(f"saved {count} frames (label {args.label}) to {path}\n{report}")
                else:
                    print(f"discarded {count} frames")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()