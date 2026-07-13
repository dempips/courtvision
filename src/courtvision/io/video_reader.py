"""Frame iterator abstraction — file now, stream later."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt


@dataclass
class VideoMetadata:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int


class VideoReader:
    """Synchronous frame iterator over a video file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Video not found: {self.path}")

        self._cap = self._open_capture()
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video: {self.path}")

        self.metadata = VideoMetadata(
            path=self.path,
            width=int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(self._cap.get(cv2.CAP_PROP_FPS)) or 30.0,
            frame_count=int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
        self._index = 0

    def _open_capture(self) -> cv2.VideoCapture:
        """Open video capture, preferring AVFoundation on macOS with decode validation."""
        if sys.platform == "darwin":
            cap = cv2.VideoCapture(str(self.path), cv2.CAP_AVFOUNDATION)
            if cap.isOpened() and self._avfoundation_decode_ok(cap):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return cap
            cap.release()

        cap = cv2.VideoCapture(str(self.path))
        return cap

    @staticmethod
    def _avfoundation_decode_ok(cap: cv2.VideoCapture) -> bool:
        """AVFoundation can emit a black first frame and shifted hues; validate decode."""
        for _ in range(5):
            ok, frame = cap.read()
            if not ok or frame is None or frame.mean() <= 1.0:
                continue
            h, _w = frame.shape[:2]
            roi = frame[int(h * 0.4) :, :]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            green = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
            if float(np.count_nonzero(green)) / green.size >= 0.05:
                return True
        return False

    def __iter__(self) -> Iterator[tuple[int, npt.NDArray[np.uint8]]]:
        return self

    def __next__(self) -> tuple[int, npt.NDArray[np.uint8]]:
        ok, frame = self._cap.read()
        if not ok:
            self._cap.release()
            raise StopIteration
        idx = self._index
        self._index += 1
        return idx, frame

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()