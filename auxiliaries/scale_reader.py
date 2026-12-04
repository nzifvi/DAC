"""Read a scale's 7-segment display through a webcam, timestamping every reading with its capture time on the host clock.

Both methods start the same way: crop the display, deskew it (LCD digits are usually italic) and
binarise it with Otsu's threshold. Then, per ScaleConfig.method:
    "mnist"     split the binary image into digits by their ink columns and classify each one with a
                pretrained MNIST network (ONNX Model Zoo mnist-12, run by OpenCV's DNN module),
                by default with weights fine-tuned on 7-segment digits (ScaleConfig.model)
    "segments"  check the seven segment areas of each of `digits` equally pitched cells and look the
                lit pattern up in PATTERNS (no model)
calibrate_scale.py chooses the crop and settings and saves them.

    with ScaleCamera(ScaleConfig.load("scale_config.json")) as camera:   # raw images of the box only
        snapshot = camera.latest()                  # Snapshot(time, image)
        times, images = camera.history()

    with ScaleReader(ScaleConfig.load("scale_config.json")) as scale:     # images, and the value read
        reading = scale.latest()                    # Reading(time, image, value, text, crop)
        times, values, texts, crops = scale.history()
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import cv2
import numpy as np

#  aaa
# f   b     Each segment's sampling box, as fractions of one digit's box (x0, y0, x1, y1), and its
#  ggg      stroke direction. A segment is lit if some whole line through its box is ink: a row for the
# e   c     horizontal strokes (a, g, d), a column for the vertical ones. Boxes stay clear of the corners,
#  ddd      where neighbouring strokes meet, so another segment's stroke never fills a whole line.
SEGMENTS = {
    "a": ((0.25, 0.00, 0.75, 0.22), "h"),
    "b": ((0.70, 0.15, 1.00, 0.38), "v"),
    "c": ((0.70, 0.62, 1.00, 0.85), "v"),
    "d": ((0.25, 0.78, 0.75, 1.00), "h"),
    "e": ((0.00, 0.62, 0.30, 0.85), "v"),
    "f": ((0.00, 0.15, 0.30, 0.38), "v"),
    "g": ((0.25, 0.36, 0.75, 0.64), "h"),
}
PAD = 0.12              # crop margin around the drawn box, as a fraction of its height
AMBIGUOUS = (0.3, 0.6)  # a best line this partly lit means misaligned or mid-change: the digit reads as "?"
PATTERNS = {  # lit segments -> character; some scales draw 6, 7 and 9 with or without the extra tail
    "abcdef": "0", "bc": "1", "abdeg": "2", "abcdg": "3", "bcfg": "4", "acdfg": "5",
    "acdefg": "6", "cdefg": "6", "abc": "7", "abcf": "7", "abcdefg": "8", "abcdfg": "9", "abcfg": "9",
    "": " ", "g": "-",
}


@dataclass
class ScaleConfig:
    camera: int = 0              # webcam index, as in /dev/videoN
    width: int = 1280            # requested webcam resolution; more pixels per segment reads more reliably
    height: int = 720
    roi: tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h around every digit position, top to bottom
    digits: int = 4              # digit positions inside the ROI, counting ones that are often blank
    decimals: int = 1            # digits after the decimal point (fixed by the scale's resolution)
    slant: float = 0.0           # degrees the digits lean right; italic LCD digits are often 5-12
    gap: float = 0.2             # fraction of each digit's pitch that is space between digits
    polarity: str = "auto"       # "dark" digits on a light background (LCD), "light" digits (LED), or "auto"
    thresholdOffset: int = 0     # added to Otsu's threshold, for glare or uneven lighting
    onFraction: float = 0.6      # a segment is lit if some line through its box is at least this much ink
    units: str = "g"
    method: str = "mnist"        # "mnist" (pretrained digit classifier) or "segments" (segment sampling)
    model: str = "mnist-12-7seg.onnx"  # mnist: file in auxiliaries/models; "mnist-12.onnx" is the original MNIST weights
    minConfidence: float = 0.9   # mnist: a digit whose top class probability is below this reads as "?"

    @classmethod
    def load(cls, path: str | Path) -> ScaleConfig:
        data = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        config = cls(**{k: v for k, v in data.items() if k in known})
        config.roi = tuple(int(v) for v in config.roi)
        return config

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @property
    def pad(self) -> int:
        """Margin kept around the ROI, so digits a few pixels outside the drawn box are still found."""
        return max(2, round(PAD * self.roi[3]))

    def crop(self, frame: np.ndarray) -> np.ndarray:
        """The ROI plus `pad` pixels on every side, in grey (edge pixels repeated past the frame's border)."""
        x, y, w, h = self.roi
        p, (H, W) = self.pad, frame.shape[:2]
        x0, y0, x1, y1 = x - p, y - p, x + w + p, y + h + p
        region = frame[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
        region = cv2.copyMakeBorder(region, max(0, -y0), max(0, y1 - H), max(0, -x0), max(0, x1 - W),
                                    cv2.BORDER_REPLICATE)
        return cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if region.ndim == 3 else region

    def box(self, frame: np.ndarray) -> np.ndarray:
        """Exactly the ROI, pixels as the webcam delivered them: no margin, no greyscale, no processing."""
        x, y, w, h = self.roi
        return frame[y:y + h, x:x + w].copy()


@dataclass
class Decoded:
    text: str                    # e.g. "12.5"; unreadable digits are "?"
    value: float                 # NaN unless every digit was read and the layout makes sense
    foreground: np.ndarray       # binarised, deskewed crop (bool), for calibration views
    cells: list[tuple[int, int]] # x range of each digit in the deskewed crop, after aligning to its strokes
    lit: list[dict[str, float]]  # per digit: fraction of each segment box that is foreground
    band: tuple[int, int]        # rows from the top of the digits to their bottom
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)  # mnist: x0, y0, x1, y1 per digit
    labels: list[str] = field(default_factory=list)                       # mnist: class per digit
    confidences: list[float] = field(default_factory=list)                # mnist: its probability


def deskew(gray: np.ndarray, slant: float, baseline: int | None = None) -> np.ndarray:
    """Undo a rightward lean of `slant` degrees: each row moves left by its height above `baseline`
    (default: the bottom row, which stays put) times tan(slant)."""
    if abs(slant) < 1e-3:
        return gray
    h, w = gray.shape
    k, baseline = math.tan(math.radians(slant)), h - 1 if baseline is None else baseline
    # With WARP_INVERSE_MAP, M maps output to input: out(x, y) = in(x + (baseline - y) k, y)
    M = np.float32([[1, -k, baseline * k], [0, 1, 0]])
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def digitCells(config: ScaleConfig) -> list[tuple[int, int]]:
    """x range of each digit in the deskewed, padded crop, before aligning to the strokes. The ROI was
    drawn around slanted digits, so once deskewed they fill it minus the lean, (h - 1) tan(slant).
    With pitch p and gap fraction r, n digits span n p - r p, so p = span / (n - r)."""
    _, _, w, h = config.roi
    lean = (h - 1) * math.tan(math.radians(config.slant))
    x0, x1 = config.pad + max(0.0, -lean), config.pad + w - max(0.0, lean)
    pitch = (x1 - x0) / (config.digits - config.gap)
    digitWidth = (1 - config.gap) * pitch
    return [(round(x0 + i * pitch), round(x0 + i * pitch + digitWidth)) for i in range(config.digits)]


# Strips the digits are aligned with, upper and lower halves scored separately so a digit with one
# stroke on that side (a "5" has c but not b) aligns as firmly as one with both
RIGHT_STRIPS = ((0.78, 0.10, 1.00, 0.45), (0.78, 0.55, 1.00, 0.90))  # b, c: every digit 0-9 lights one
LEFT_STRIPS = ((0.00, 0.10, 0.22, 0.45), (0.00, 0.55, 0.22, 0.90))   # f, e: lit in 0, 2, 4, 5, 6, 8, 9
MIN_CONTRAST = 20      # grey levels between the two Otsu classes; less than this means nothing is lit
MIDDLE_INK = 0.04      # a digit's middle third holds at least a/g/d strokes; blanks and "1" hold none
ALIGN_MIN = 0.5       # a strip on a digit's own stroke is >= ~0.65 covered, even for thin strokes
SHIFT_SEARCH = 0.2     # each digit may sit this fraction of its width either side of where the box puts it
WIDTH_SLACK = 0.15     # and be this fraction wider or narrower than the box's spacing implies
BAND_SLACK = 0.12      # the digits' top and bottom may sit this fraction of the height off the box's edges


class _Integral:
    """Box sums of a bool image in O(1) each, via its integral image."""

    def __init__(self, image: np.ndarray):
        self.S = cv2.integral(image.astype(np.uint8)).astype(np.int64)
        self.h, self.w = image.shape

    def _clip(self, x0: float, y0: float, x1: float, y1: float) -> tuple[int, int, int, int]:
        x0, x1 = int(np.clip(round(x0), 0, self.w)), int(np.clip(round(x1), 0, self.w))
        y0, y1 = int(np.clip(round(y0), 0, self.h)), int(np.clip(round(y1), 0, self.h))
        return x0, y0, max(x1, min(x0 + 1, self.w)), max(y1, min(y0 + 1, self.h))

    def coverage(self, x0: float, y0: float, x1: float, y1: float) -> float:
        """Fraction of the box that is foreground."""
        x0, y0, x1, y1 = self._clip(x0, y0, x1, y1)
        area = (x1 - x0) * (y1 - y0)
        S = self.S
        return float(S[y1, x1] - S[y0, x1] - S[y1, x0] + S[y0, x0]) / area if area > 0 else 0.0

    def bestLine(self, x0: float, y0: float, x1: float, y1: float, direction: str) -> float:
        """Largest fraction of foreground along one row ("h") or one column ("v") of the box."""
        x0, y0, x1, y1 = self._clip(x0, y0, x1, y1)
        S = self.S
        if x1 <= x0 or y1 <= y0:
            return 0.0
        if direction == "h":   # per-row sums across x0..x1
            rows = (S[y0 + 1:y1 + 1, x1] - S[y0:y1, x1]) - (S[y0 + 1:y1 + 1, x0] - S[y0:y1, x0])
            return float(rows.max()) / (x1 - x0)
        cols = (S[y1, x0 + 1:x1 + 1] - S[y1, x0:x1]) - (S[y0, x0 + 1:x1 + 1] - S[y0, x0:x1])
        return float(cols.max()) / (y1 - y0)


def binarise(crop: np.ndarray, config: ScaleConfig) -> np.ndarray:
    """Padded crop -> deskewed bool image of lit segments (all False if the display is blank or off)."""
    roiBottom = config.pad + config.roi[3] - 1
    gray = cv2.GaussianBlur(deskew(crop, config.slant, baseline=roiBottom), (3, 3), 0)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = float(np.clip(otsu + config.thresholdOffset, 0, 255))
    dark, light = gray < threshold, gray > threshold
    if config.polarity == "dark":
        foreground = dark
    elif config.polarity == "light":
        foreground = light
    else:  # lit segments are always the minority of the display, even on "8888"
        foreground = dark if dark.mean() <= light.mean() else light
    if foreground.any() and (~foreground).any():
        if abs(float(gray[foreground].mean()) - float(gray[~foreground].mean())) < MIN_CONTRAST:
            return np.zeros_like(foreground)  # Otsu split noise, not segments from background
    return foreground


def digitBand(foreground: np.ndarray, config: ScaleConfig) -> tuple[int, int]:
    """Rows from the top of the digits to their bottom. Fitted to the ink when it looks like whole
    digits close to the drawn box, so a box drawn a few pixels off still lines up; otherwise the box's
    own top and bottom, e.g. for "----", which has no top or bottom strokes."""
    p, h = config.pad, config.roi[3]
    ink = foreground[:, p:p + config.roi[2]].mean(axis=1)
    rows = (ink > 0.02) & (ink < 0.9)  # > 0.9 is a solid edge (bezel), not digit strokes
    # Join short breaks (rows between the b and c strokes of a "1" or "7" carry no ink), then take the
    # run of ink rows that overlaps the box the most
    gapRows = max(1, round(0.12 * h))
    runs, start = [], None
    for i, on in enumerate(np.append(rows, False)):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if runs and start - runs[-1][1] <= gapRows:
                runs[-1] = (runs[-1][0], i)
            else:
                runs.append((start, i))
            start = None
    if runs:
        top, bottom = max(runs, key=lambda r: min(r[1], p + h) - max(r[0], p))
        if abs(top - p) <= BAND_SLACK * h and abs(bottom - (p + h)) <= BAND_SLACK * h:
            return top, bottom
    return p, p + h


def _alignedShift(scores: np.ndarray, shifts: np.ndarray, near: float = 0.0) -> int | None:
    """Shift putting a strip on the middle of its strokes, or None if there are no strokes. Strokes
    wider than the strip score the same over a range of shifts, so take the middle of the best run
    of shifts closest to `near`."""
    best = float(scores.max())
    if best < ALIGN_MIN:  # nothing there, or only the edge of a neighbour's stroke
        return None
    good = np.flatnonzero(scores >= best - 0.02)
    runs = np.split(good, np.flatnonzero(np.diff(good) > 1) + 1)
    middles = [(shifts[r[0]] + shifts[r[-1]]) / 2 for r in runs]
    return round(min(middles, key=lambda m: abs(m - near)))


def _alignDigit(image: _Integral, x0: int, x1: int, top: int, bandHeight: int) -> tuple[int, int] | None:
    """Move the digit's right edge onto its b/c strokes, and its left edge onto its e/f strokes when it
    has any (within WIDTH_SLACK of the spacing). None if it has no right-hand strokes (blank or "-")."""
    width = x1 - x0

    def strips(xa: float, boxes) -> float:  # the better aligned of the two halves
        return max(image.coverage(xa + bx0 * width, top + by0 * bandHeight, xa + bx1 * width, top + by1 * bandHeight)
                   for bx0, by0, bx1, by1 in boxes)

    reach = round(SHIFT_SEARCH * width)
    shifts = np.arange(-reach, reach + 1)
    right = _alignedShift(np.array([strips(x0 + s, RIGHT_STRIPS) for s in shifts]), shifts)
    if right is None:
        return None
    slack = round(WIDTH_SLACK * width)
    leftShifts = np.arange(right - slack, right + slack + 1)
    left = _alignedShift(np.array([strips(x0 + s, LEFT_STRIPS) for s in leftShifts]), leftShifts, near=right)
    return x0 + (right if left is None else left), x1 + right


def decodeSegments(crop: np.ndarray, config: ScaleConfig) -> Decoded:
    foreground = binarise(crop, config)
    image = _Integral(foreground)
    top, bottom = digitBand(foreground, config)
    bandHeight = bottom - top

    nominal = digitCells(config)
    # Only digits with ink in their middle third are aligned. A blank has nothing of its own to align
    # to and would slide onto a neighbour's stroke when the gap is narrow; a "1" has no middle and is
    # placed like a blank, which still puts its b and c boxes on its strokes
    aligned = [_alignDigit(image, x0, x1, top, bandHeight)
               if image.coverage(x0 + 0.3 * (x1 - x0), top, x0 + 0.7 * (x1 - x0), bottom) >= MIDDLE_INK else None
               for x0, x1 in nominal]
    # Blanks, "1" and "-" aren't aligned: place them by the spacing from the nearest digit that
    # did align, so the box's error doesn't build up across the display and push their boxes onto a
    # neighbour's strokes
    anchors = [i for i, cell in enumerate(aligned) if cell is not None]
    pitch = (nominal[-1][0] - nominal[0][0]) / max(1, len(nominal) - 1)
    cells = []
    for i, cell in enumerate(aligned):
        if cell is None and anchors:
            j = min(anchors, key=lambda a: abs(a - i))
            offset = round(aligned[j][1] - nominal[j][1] + (i - j) * pitch - (nominal[i][0] - nominal[j][0]))
            cell = (nominal[i][0] + offset, nominal[i][1] + offset)
        cells.append(cell or nominal[i])

    chars, lit = [], []
    for x0, x1 in cells:
        fractions = {}
        for name, ((bx0, by0, bx1, by1), direction) in SEGMENTS.items():
            fractions[name] = image.bestLine(x0 + bx0 * (x1 - x0), top + by0 * bandHeight,
                                             x0 + bx1 * (x1 - x0), top + by1 * bandHeight, direction)
        lit.append(fractions)
        if any(AMBIGUOUS[0] < f < AMBIGUOUS[1] for f in fractions.values()):
            chars.append("?")  # a partly lit line: misaligned or mid-change; better unread than wrong
            continue
        key = "".join(name for name, f in fractions.items() if f >= config.onFraction)
        chars.append(PATTERNS.get(key, "?"))

    text, value = _assemble(chars, config.decimals)
    return Decoded(text, value, foreground, cells, lit, (top, bottom))


MODELS = Path(__file__).with_name("models")
# The pretrained MNIST network from the ONNX Model Zoo, and the same network fine-tuned on 7-segment digits
# (same graph, new weights; raw MNIST reads a 7-segment 6 as 5 and is confidently wrong on about half of numbers)
MNIST_URL = "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mnist/model/mnist-12.onnx"
MNIST_SHA256 = "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd"
_nets: dict[str, cv2.dnn.Net] = {}
_netLock = threading.Lock()


def mnistNet(name: str) -> cv2.dnn.Net:
    """A digit classifier in auxiliaries/models: input 1x1x28x28 float, white digit on black, 0-255;
    output 10 logits; batch size fixed at 1. The original mnist-12.onnx (~26 kB) downloads if missing."""
    if name not in _nets:
        path = MODELS / name
        if not path.exists():
            if name != "mnist-12.onnx":
                raise FileNotFoundError(f"{path} is missing: put {name} in auxiliaries/models")
            MODELS.mkdir(parents=True, exist_ok=True)
            print(f"downloading the MNIST model to {path}")
            data = urllib.request.urlopen(MNIST_URL, timeout=30).read()
            if hashlib.sha256(data).hexdigest() != MNIST_SHA256:
                raise RuntimeError(f"downloaded MNIST model doesn't match its checksum; get it from {MNIST_URL}")
            path.write_bytes(data)
        _nets[name] = cv2.dnn.readNetFromONNX(str(path))
    return _nets[name]


def toMnist(digit: np.ndarray) -> np.ndarray:
    """A cropped digit (bool, ink True) as MNIST shows digits: gaps between segments closed, scaled so
    its longer side is 20 px, then placed in 28 x 28 with its centre of mass in the middle; 0-255."""
    h, w = digit.shape
    image = digit.astype(np.uint8) * 255
    k = max(1, round(0.08 * h))  # bridge the small gaps between a 7-segment digit's bars
    image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    scale = 20 / max(h, w)
    image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    out = np.zeros((28, 28), np.float32)
    rh, rw = image.shape
    m = cv2.moments(image)
    cy, cx = (m["m01"] / m["m00"], m["m10"] / m["m00"]) if m["m00"] > 0 else (rh / 2, rw / 2)
    y0 = int(np.clip(round(14 - cy), 0, 28 - rh))
    x0 = int(np.clip(round(14 - cx), 0, 28 - rw))
    out[y0:y0 + rh, x0:x0 + rw] = image
    return out


def classifyDigit(digit: np.ndarray, model: str) -> tuple[int, float]:
    """(class, probability) from the digit network."""
    with _netLock:
        net = mnistNet(model)
        net.setInput(toMnist(digit)[None, None])
        logits = net.forward()[0].astype(np.float64)
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    best = int(probabilities.argmax())
    return best, float(probabilities[best])


def fitCells(foreground: np.ndarray, top: int, bottom: int, config: ScaleConfig) -> list[tuple[int, int]]:
    """The calibrated row of digit cells, slid (up to half a pitch) and scaled (+-6%) to hold as much ink
    as possible. Anchored at the right-hand digit, which is always lit; ties go to the smallest change."""
    nominal = digitCells(config)
    n = len(nominal)
    width = float(np.mean([x1 - x0 for x0, x1 in nominal]))
    pitch = (nominal[-1][0] - nominal[0][0]) / (n - 1) if n > 1 else width / (1 - config.gap)
    right = nominal[-1][1]
    ink = np.concatenate([[0.0], np.cumsum(foreground[top:bottom].sum(axis=0))])
    columns = len(ink) - 1

    def cells(shift: int, scale: float) -> np.ndarray:
        x1 = right + shift - scale * pitch * np.arange(n - 1, -1, -1)
        return np.stack([x1 - scale * width, x1], axis=1).round().astype(int).clip(0, columns)

    candidates = []
    for scale in np.linspace(0.94, 1.06, 13):
        reach = round(0.5 * pitch * scale)
        for shift in range(-reach, reach + 1):
            c = cells(shift, scale)
            candidates.append((float((ink[c[:, 1]] - ink[c[:, 0]]).sum()), abs(shift) + pitch * abs(scale - 1), shift, scale))
    best = max(c[0] for c in candidates)
    _, _, shift, scale = min((c for c in candidates if c[0] >= 0.995 * best), key=lambda c: c[1])
    return [tuple(c) for c in cells(shift, scale)]


def digitCrops(foreground: np.ndarray, top: int, bottom: int,
               config: ScaleConfig) -> list[tuple[tuple[int, int, int, int], np.ndarray] | None]:
    """Per digit position, its box (x0, y0, x1, y1) and its own ink inside that box, or None if blank.
    Decimal points and specks are dropped. Each remaining blob of ink goes to the fitted cell it mostly
    overlaps, so a digit drawn as separate segments stays whole and a neighbour's strokes never get in;
    a blob spread over two cells (digits touching) is cut at the middle of the gap."""
    height = bottom - top
    band = foreground[top:bottom]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8), connectivity=8)
    cells = fitCells(foreground, top, bottom, config)
    starts, ends = np.array([c[0] for c in cells]), np.array([c[1] for c in cells])
    # columns -> cell, splitting each gap at its middle
    edges = np.concatenate([[0], (ends[:-1] + starts[1:]) / 2, [band.shape[1]]])
    columnCell = np.clip(np.searchsorted(edges, np.arange(band.shape[1]), side="right") - 1, 0, len(cells) - 1)
    owner = np.full(band.shape, -1, dtype=np.int32)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < 0.002 * height * height:
            continue  # speck
        if h < 0.25 * height and w < 0.3 * height and y > 0.6 * height:
            continue  # decimal point
        overlap = np.clip(np.minimum(x + w, ends) - np.maximum(x, starts), 0, None)
        pixels = labels == i
        if overlap.max() >= 0.6 * w:
            owner[pixels] = int(overlap.argmax())
        else:
            owner[pixels] = columnCell[np.nonzero(pixels)[1]]
    results: list[tuple[tuple[int, int, int, int], np.ndarray] | None] = []
    for j, (x0, x1) in enumerate(cells):
        mine = owner == j
        if mine.sum() < 0.02 * height * max(1, x1 - x0):  # (almost) no ink: a blank position
            results.append(None)
            continue
        rows, cols = np.flatnonzero(mine.any(axis=1)), np.flatnonzero(mine.any(axis=0))
        r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
        results.append(((c0, top + r0, c1, top + r1), mine[r0:r1, c0:c1]))
    return results


def decodeMnist(crop: np.ndarray, config: ScaleConfig) -> Decoded:
    foreground = binarise(crop, config)
    top, bottom = digitBand(foreground, config)
    height = bottom - top
    crops = digitCrops(foreground, top, bottom, config)
    chars, labels, confidences, found = [], [], [], []
    for item in crops:
        if item is None:
            chars.append(" ")
            continue
        (x0, y0, x1, y1), digitInk = item
        middle = (y0 + y1) / 2 - top
        if (y1 - y0) < 0.35 * height and 0.3 * height < middle < 0.7 * height:
            label, probability = "-", 1.0  # a lone middle bar; MNIST has no minus sign
        else:
            digit, probability = classifyDigit(digitInk, config.model)
            label = str(digit)
        found.append((x0, y0, x1, y1))
        labels.append(label)
        confidences.append(probability)
        chars.append(label if probability >= config.minConfidence else "?")
    text, value = _assemble(chars, config.decimals)
    return Decoded(text, value, foreground, [(b[0], b[2]) for b in found], [], (top, bottom),
                   found, labels, confidences)


def decode(crop: np.ndarray, config: ScaleConfig) -> Decoded:
    return decodeMnist(crop, config) if config.method == "mnist" else decodeSegments(crop, config)


def _assemble(chars: list[str], decimals: int) -> tuple[str, float]:
    """Join the digits and place the decimal point. Leading blanks are normal (" 12.5"); a blank
    anywhere else, a '-' after the first character, or an unknown pattern means a misread."""
    split = len(chars) - decimals
    whole, frac = "".join(chars[:split]).lstrip(), "".join(chars[split:])
    if decimals and not whole:
        whole = "0"  # some scales blank the leading zero of "0.5"
    text = f"{whole}.{frac}" if decimals else whole
    body = whole + frac
    valid = ("?" not in body and " " not in body and "-" not in body[1:]
             and any(c.isdigit() for c in body))
    return text, (float(text) if valid else math.nan)


@dataclass
class Snapshot:
    time: float        # when the webcam captured the frame, on time.monotonic()'s clock (see ScaleCamera.stamped)
    image: np.ndarray  # the ROI exactly as the webcam delivered it (BGR, unprocessed)


@dataclass
class Reading(Snapshot):
    value: float = math.nan          # NaN if the display couldn't be read
    text: str = ""
    crop: np.ndarray | None = None   # the display region plus margin, grey: what decoding starts from


def openWebcam(index: int, width: int, height: int, warmup: float = 3.0) -> cv2.VideoCapture:
    """Open /dev/video<index> and wait for a first frame (webcams often return nothing for ~1 s)."""
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open webcam {index} (/dev/video{index}); list cameras with: v4l2-ctl --list-devices")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep the newest frame, so timestamps aren't a queue behind
    deadline = time.monotonic() + warmup
    while time.monotonic() < deadline:
        ok, _ = cap.read()
        if ok:
            return cap
        time.sleep(0.05)
    cap.release()
    raise RuntimeError(f"webcam {index} opened but returned no frames within {warmup:.0f} s")


STAMP_MAX_AGE = 1.0  # s: a capture stamp older than this when read() returns isn't on time.monotonic()'s clock


class ScaleCamera:
    """Captures the scale through the webcam on its own thread for as long as it's open, keeping every
    frame's ROI exactly as delivered, with its capture time. Nothing is decoded.

    Frames are timed by the kernel's capture stamp where it can be used: V4L2 stamps each buffer as the
    webcam's data arrives, and uvcvideo uses CLOCK_MONOTONIC, the clock behind time.monotonic() on Linux.
    That leaves out the decoding and queueing that come before read() returns (tens of ms). With
    another backend or clock, `stamped` is False and frames are timed when read() returns."""

    def __init__(self, config: ScaleConfig):
        if config.roi[2] <= 0 or config.roi[3] <= 0:
            raise ValueError("scale config has no box: run calibrate_scale.py first")
        self.config = config
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._snapshots: list[Snapshot] = []
        self.error: Exception | None = None
        self.stamped = False

    def __enter__(self):
        self._cap = openWebcam(self.config.camera, self.config.width, self.config.height)
        frameHeight = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frameWidth = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        x, y, w, h = self.config.roi
        if x + w > frameWidth or y + h > frameHeight:
            self._cap.release()
            raise ValueError(f"scale ROI {self.config.roi} lies outside the webcam's {frameWidth}x{frameHeight} "
                             "frame: rerun calibrate_scale.py")
        self.stamped = self._captureStamp(time.monotonic()) is not None  # openWebcam has read a frame
        self._thread = threading.Thread(target=self._run, name="scale camera", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()

    def _run(self) -> None:
        failures = 0
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            now = time.monotonic()
            if not ok:
                failures += 1
                if failures > 100:  # about a second of nothing: unplugged
                    self.error = RuntimeError(f"webcam {self.config.camera} stopped returning frames")
                    return
                time.sleep(0.01)
                continue
            failures = 0
            stamp = self._captureStamp(now) if self.stamped else None
            snapshot = self._snapshot(frame, now if stamp is None else stamp)
            with self._lock:
                self._snapshots.append(snapshot)

    def _snapshot(self, frame: np.ndarray, captured: float) -> Snapshot:
        return Snapshot(captured, self.config.box(frame))

    def _captureStamp(self, returned: float) -> float | None:
        """The V4L2 buffer timestamp of the frame just read, in seconds, if it's on time.monotonic()'s
        clock: no later than read() returning and not long before it. None otherwise."""
        stamp = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        return stamp if returned - STAMP_MAX_AGE <= stamp <= returned + 1e-3 else None

    def latest(self) -> Snapshot | None:
        with self._lock:
            return self._snapshots[-1] if self._snapshots else None

    def snapshots(self, since: float = -math.inf) -> list[Snapshot]:
        """Every frame captured at or after `since` (time.monotonic()), in time order."""
        with self._lock:
            return sorted((s for s in self._snapshots if s.time >= since), key=lambda s: s.time)

    def history(self, since: float = -math.inf) -> tuple[np.ndarray, list[np.ndarray]]:
        """(times, images) of every frame captured at or after `since` (time.monotonic()), in time order."""
        snapshots = self.snapshots(since)
        return np.array([s.time for s in snapshots], dtype=np.float64), [s.image for s in snapshots]


class ScaleReader(ScaleCamera):
    """A ScaleCamera that also reads the display off every frame (needs the full calibration)."""

    def _snapshot(self, frame: np.ndarray, captured: float) -> Reading:
        crop = self.config.crop(frame)
        result = decode(crop, self.config)
        return Reading(captured, self.config.box(frame), result.value, result.text, crop)

    def history(self, since: float = -math.inf) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
        """(times, values, texts, crops) of every reading taken at or after `since` (time.monotonic()),
        in time order."""
        readings = self.snapshots(since)
        times = np.array([r.time for r in readings], dtype=np.float64)
        values = np.array([r.value for r in readings], dtype=np.float32)
        texts = np.array([r.text for r in readings], dtype=str)
        return times, values, texts, [r.crop for r in readings]


def pairReadings(frameTimes: np.ndarray, readingTimes: np.ndarray, readingValues: np.ndarray,
                 maxGap: float) -> tuple[np.ndarray, np.ndarray]:
    """For each frame, the index of the readable reading nearest in time (-1 if none is within maxGap
    seconds) and the gap, reading time - frame time. Unreadable readings (NaN, e.g. caught while the
    display was changing) are skipped. readingTimes must be sorted."""
    index = np.full(len(frameTimes), -1, dtype=np.int64)
    gap = np.full(len(frameTimes), np.nan)
    valid = np.flatnonzero(np.isfinite(readingValues))
    if valid.size == 0 or len(frameTimes) == 0:
        return index, gap
    validTimes = readingTimes[valid]
    after = np.clip(np.searchsorted(validTimes, frameTimes), 0, len(validTimes) - 1)
    before = np.clip(after - 1, 0, len(validTimes) - 1)
    nearest = np.where(np.abs(validTimes[after] - frameTimes) < np.abs(validTimes[before] - frameTimes), after, before)
    gap = validTimes[nearest] - frameTimes
    close = np.abs(gap) <= maxGap
    index[close] = valid[nearest[close]]
    return index, gap


def steadyAround(frameTimes: np.ndarray, readingTimes: np.ndarray, readingValues: np.ndarray,
                 window: float) -> np.ndarray:
    """True where every readable reading within `window` seconds either side of a frame shows the same
    value, with at least one on each side: the display wasn't changing around the frame. A window
    rather than just the neighbouring readings also covers the webcam's own delay (its frames show the
    display as it was some tens of ms before they're timestamped). readingTimes must be sorted."""
    steady = np.zeros(len(frameTimes), dtype=bool)
    valid = np.flatnonzero(np.isfinite(readingValues))
    if valid.size == 0 or len(frameTimes) == 0:
        return steady
    times, values = readingTimes[valid], readingValues[valid]
    changes = np.concatenate([[0], np.cumsum(values[1:] != values[:-1])])  # changes up to each reading
    lo = np.searchsorted(times, frameTimes - window, side="left")
    split = np.searchsorted(times, frameTimes, side="left")
    hi = np.searchsorted(times, frameTimes + window, side="right")
    hasBoth = (split > lo) & (hi > split)
    last = np.clip(hi - 1, 0, len(times) - 1)
    steady[hasBoth] = (changes[last] - changes[np.clip(lo, 0, len(times) - 1)])[hasBoth] == 0
    return steady