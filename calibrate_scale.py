"""Set up reading the scale through the webcam: box its display and tune the digit layout.

    python calibrate_scale.py                 # webcam 0, writes scale_config.json
    python calibrate_scale.py --camera 2      # another webcam (list them: v4l2-ctl --list-devices)
    python calibrate_scale.py --reselect      # draw the box again instead of reusing the saved one

1. Drag a box around the digits and press ENTER or SPACE: top of the digits to their bottom, and from
   the left edge of the leftmost digit position (even if it's usually blank) to the right edge of the
   last digit. Digits at least 60 px tall read reliably: move the webcam closer if they're smaller.
2. Put a weight on the scale and set the sliders until the value read matches the display. With the
   MNIST method (default) the grey cells should sit over the digit positions, each digit gets a box
   with its label and confidence (green >= minConfidence, else orange and read as "?"), and the strip
   at the bottom is exactly what the network sees. With --method segments every lit segment's box
   should be green (unlit red; yellow means half lit, and the digit reads as "?"):
       digits    digit positions in the box, counting usually-blank ones
       decimals  digits after the decimal point
       slant     lean of the digits, 0.1 degree steps around 0 (LCD digits are often 5-12 degrees)
       gap       space between digits, as % of the digit spacing
       thresh    added to the automatic threshold, for glare or uneven lighting
       polarity  0 auto, 1 dark digits (LCD), 2 lit digits (LED)
   Check a few weights, including ones with blank leading digits.
3. S saves and quits, R redraws the box, Q or Esc quits without saving.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from auxiliaries.scale_reader import (AMBIGUOUS, SEGMENTS, ScaleConfig, decode, deskew, digitBand, digitCrops,
                                     fitCells, openWebcam, toMnist)

WINDOW = "scale calibration"
MIN_DIGIT_HEIGHT = 60          # px; below this some frames read as "?"
VIEW_HEIGHT = 220              # the enlarged display views are drawn this tall
SLANT_RANGE = 20.0             # slider covers -20.0 to +20.0 degrees
POLARITIES = ("auto", "dark", "light")


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("scale_config.json"), help="file to read and write")
    parser.add_argument("--camera", type=int, help="webcam index (default: from the config, else 0)")
    parser.add_argument("--width", type=int, help="webcam width (default: from the config, else 1280)")
    parser.add_argument("--height", type=int, help="webcam height (default: from the config, else 720)")
    parser.add_argument("--units", help="units the scale shows (default: from the config, else g)")
    parser.add_argument("--method", choices=("mnist", "segments"), help="how digits are read (default: from the config, else mnist)")
    parser.add_argument("--model", help="digit network in auxiliaries/models (default: from the config, else mnist-12-7seg.onnx)")
    parser.add_argument("--reselect", action="store_true", help="draw the display box again")
    return parser.parse_args()


def selectDisplay(cap: cv2.VideoCapture) -> tuple[int, int, int, int] | None:
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("webcam returned no frame")
    box = cv2.selectROI("drag a box around the digits, then ENTER", frame, showCrosshair=False)
    cv2.destroyWindow("drag a box around the digits, then ENTER")
    return tuple(int(v) for v in box) if box[2] > 0 and box[3] > 0 else None


def makeSliders(config: ScaleConfig) -> None:
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    noop = lambda _: None
    cv2.createTrackbar("digits", WINDOW, config.digits, 8, noop)
    cv2.createTrackbar("decimals", WINDOW, config.decimals, 4, noop)
    cv2.createTrackbar("slant", WINDOW, round((config.slant + SLANT_RANGE) * 10), round(2 * SLANT_RANGE * 10), noop)
    cv2.createTrackbar("gap %", WINDOW, round(config.gap * 100), 50, noop)
    cv2.createTrackbar("thresh", WINDOW, config.thresholdOffset + 60, 120, noop)
    cv2.createTrackbar("polarity", WINDOW, POLARITIES.index(config.polarity), 2, noop)


def readSliders(config: ScaleConfig) -> None:
    config.digits = max(1, cv2.getTrackbarPos("digits", WINDOW))
    config.decimals = min(cv2.getTrackbarPos("decimals", WINDOW), config.digits - 1)
    config.slant = cv2.getTrackbarPos("slant", WINDOW) / 10 - SLANT_RANGE
    config.gap = min(cv2.getTrackbarPos("gap %", WINDOW), 50) / 100
    config.thresholdOffset = cv2.getTrackbarPos("thresh", WINDOW) - 60
    config.polarity = POLARITIES[cv2.getTrackbarPos("polarity", WINDOW)]


def drawLayout(crop: np.ndarray, config: ScaleConfig) -> tuple[np.ndarray, np.ndarray, str, float]:
    """Deskewed display and its foreground, enlarged, with each digit's aligned box and segment boxes."""
    result = decode(crop, config)
    drawLayout.lastForeground = result.foreground
    scale = VIEW_HEIGHT / crop.shape[0]
    baseline = config.pad + config.roi[3] - 1
    grey = cv2.cvtColor(deskew(crop, config.slant, baseline=baseline), cv2.COLOR_GRAY2BGR)
    mask = cv2.cvtColor(result.foreground.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
    grey, mask = (cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) for im in (grey, mask))
    top, bottom = result.band
    p = lambda x, y: (int(round(x * scale)), int(round(y * scale)))
    for view in (grey, mask):  # the box as drawn, in blue
        cv2.rectangle(view, p(config.pad, config.pad), p(config.pad + config.roi[2], config.pad + config.roi[3]), (255, 120, 0), 1)
    if config.method == "mnist":
        for x0, x1 in fitCells(result.foreground, top, bottom, config):  # the fitted digit positions
            cv2.rectangle(mask, p(x0, top), p(x1, bottom), (150, 150, 150), 1)
        for (x0, y0, x1, y1), label, confidence in zip(result.boxes, result.labels, result.confidences):
            colour = (0, 200, 0) if confidence >= config.minConfidence else (0, 140, 255)
            cv2.rectangle(mask, p(x0, y0), p(x1, y1), colour, 2)
            cv2.putText(mask, f"{label} {confidence:.0%}", (p(x0, y0)[0] + 2, p(x0, y0)[1] + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
    for (x0, x1), fractions in zip(result.cells, result.lit):  # segments method only
        cv2.rectangle(mask, p(x0, top), p(x1, bottom), (200, 200, 200), 1)
        for name, ((bx0, by0, bx1, by1), _) in SEGMENTS.items():
            f = fractions[name]
            colour = (0, 220, 255) if AMBIGUOUS[0] < f < AMBIGUOUS[1] else (0, 200, 0) if f >= config.onFraction else (0, 0, 255)
            cv2.rectangle(mask, p(x0 + bx0 * (x1 - x0), top + by0 * (bottom - top)),
                          p(x0 + bx1 * (x1 - x0), top + by1 * (bottom - top)), colour, 2)
    return grey, mask, result.text, result.value


def compose(frame: np.ndarray, crop: np.ndarray, config: ScaleConfig, history: list[str]) -> tuple[np.ndarray, str, float]:
    grey, mask, text, value = drawLayout(crop, config)
    width = max(grey.shape[1], 640)
    pad = lambda im: cv2.copyMakeBorder(im, 0, 0, 0, width - im.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40))
    x, y, w, h = config.roi
    overview = frame.copy()
    cv2.rectangle(overview, (x, y), (x + w, y + h), (255, 120, 0), 2)
    overview = cv2.resize(overview, (width, round(frame.shape[0] * width / frame.shape[1])))

    read = math.isfinite(value)
    steady = len(history) >= 10 and len(set(history[-10:])) == 1
    status = np.full((110, width, 3), 30, np.uint8)
    cv2.putText(status, f"{text if text.strip() else '(blank)'} {config.units}" if read else f"{text!r}  unreadable",
                (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 220, 0) if read else (0, 0, 255), 2)
    cv2.putText(status, "steady" if steady else "changing", (width - 140, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 220, 0) if steady else (0, 200, 255), 2)
    note = f"digits {h} px tall" + ("" if h >= MIN_DIGIT_HEIGHT else f" - under {MIN_DIGIT_HEIGHT}: move the webcam closer")
    cv2.putText(status, note, (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220) if h >= MIN_DIGIT_HEIGHT else (0, 0, 255), 1)
    cv2.putText(status, "S save   R redraw box   Q/Esc quit", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)
    rows = [overview, pad(grey), pad(mask)]
    if config.method == "mnist":  # what the network sees, one 28 x 28 input per digit, enlarged
        foreground = drawLayout.lastForeground
        top, bottom = digitBand(foreground, config)
        inputs = [toMnist(item[1]) for item in digitCrops(foreground, top, bottom, config) if item is not None]
        if inputs:
            strip = cv2.resize(np.hstack(inputs).astype(np.uint8), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            strip = cv2.cvtColor(strip[:, :width], cv2.COLOR_GRAY2BGR)
            rows.append(pad(strip))
    return np.vstack(rows + [status]), text, value


def main() -> None:
    args = parseArgs()
    config = ScaleConfig.load(args.config) if args.config.exists() else ScaleConfig()
    for name in ("camera", "width", "height", "units", "method", "model"):
        if getattr(args, name) is not None:
            setattr(config, name, getattr(args, name))

    cap = openWebcam(config.camera, config.width, config.height)
    try:
        if args.reselect or config.roi[2] <= 0:
            roi = selectDisplay(cap)
            if roi is None:
                print("no box drawn; nothing saved")
                return
            config.roi = roi
        makeSliders(config)
        history: list[str] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            readSliders(config)
            view, text, _ = compose(frame, config.crop(frame), config, history)
            history = (history + [text])[-30:]
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("quit without saving")
                return
            if key == ord("r"):
                cv2.destroyWindow(WINDOW)
                roi = selectDisplay(cap)
                config.roi = roi or config.roi
                makeSliders(config)
            if key == ord("s"):
                config.save(args.config)
                print(f"saved {args.config}: {config}")
                return
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()