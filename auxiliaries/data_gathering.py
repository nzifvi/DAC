from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from .camera import Camera


class FrameBuffer:
    def __init__(self, frameShape: tuple[int, ...], capacity: int = 256):
        self._frames = np.empty((capacity, *frameShape), dtype=np.uint8)
        self._timestampsUs = np.empty(capacity, dtype=np.uint64)
        self.count = 0

    def append(self, frame: np.ndarray, timestampUs: int) -> None:
        if self.count == len(self._frames):
            self._frames = np.concatenate([self._frames, np.empty_like(self._frames)])
            self._timestampsUs = np.concatenate([self._timestampsUs, np.empty_like(self._timestampsUs)])
        self._frames[self.count] = frame
        self._timestampsUs[self.count] = timestampUs
        self.count += 1

    @property
    def frames(self) -> np.ndarray:
        return self._frames[:self.count]

    @property
    def timestampsUs(self) -> np.ndarray:
        return self._timestampsUs[:self.count]


class FrameRecorder:
    def __init__(self, camera: Camera, directory: str | Path = "data"):
        self.camera = camera
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.label: int | None = None
        self.buffer: FrameBuffer | None = None
        self._savePath: Path | None = None
        self._thread: threading.Thread | None = None
        self._stopEvent = threading.Event()
        self._error: Exception | None = None

    @property
    def count(self) -> int:
        return self.buffer.count if self.buffer is not None else 0

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def begin(self, label: int, overwrite: bool = False, path: str | Path | None = None) -> None:
        path = self._path(label) if path is None else self._npzPath(path)
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} already exists")
        self._halt()
        self.label, self.buffer, self._error, self._savePath = label, None, None, path

    def start(self, interval: float = 0.0, count: int | None = None) -> None:
        if self.label is None:
            raise RuntimeError("call begin(label) first")
        if self.running:
            raise RuntimeError("a run is already going")
        target = None if count is None else self.count + count
        self._stopEvent.clear()
        self._thread = threading.Thread(target=self._run, args=(interval, target), daemon=True)
        self._thread.start()

    def wait(self, timeout: float | None = None) -> bool:
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                return False
            self._thread = None
        self._raiseError()
        return True

    def stop(self) -> int:
        self._halt()
        self._raiseError()
        return self.count

    def save(self) -> Path:
        if self.label is None:
            raise RuntimeError("call begin(label) first")
        self.stop()
        if self.buffer is None:
            raise RuntimeError("no frames recorded")
        path = self._savePath
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, frames=self.buffer.frames, timestampsUs=self.buffer.timestampsUs, label=self.label)
        self.label, self.buffer, self._savePath = None, None, None
        return path

    def _run(self, interval: float, target: int | None) -> None:
        nextSample = time.monotonic()
        try:
            while not self._stopEvent.is_set() and (target is None or self.count < target):
                frame = self.camera.getFrame()
                now = time.monotonic()
                if now < nextSample:
                    continue
                if self.buffer is None:
                    self.buffer = FrameBuffer(frame.shape, capacity=target or 256)
                self.buffer.append(frame, self.camera.lastTimestampUs)
                nextSample += interval
                if nextSample <= now:
                    nextSample = now + interval
        except Exception as e:
            self._error = e

    def _halt(self) -> None:
        if self._thread is not None:
            self._stopEvent.set()
            self._thread.join()
            self._thread = None

    def _raiseError(self) -> None:
        if self._error is not None:
            error, self._error = self._error, None
            raise error

    def _path(self, label: int) -> Path:
        return self.directory / f"label_{label:04d}.npz"

    @staticmethod
    def _npzPath(path: str | Path) -> Path:
        # np.savez appends ".npz" to any name that lacks it, so normalise up front;
        # otherwise the exists() check and the returned Path name a file that never gets written
        path = Path(path)
        return path if path.suffix == ".npz" else path.with_name(path.name + ".npz")