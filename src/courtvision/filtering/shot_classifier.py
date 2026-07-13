"""Broadcast rally camera classifier."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from courtvision.config import CourtVisionConfig, resolve_weights_path
from courtvision.models import WeightsNotFoundError

logger = logging.getLogger(__name__)


class ShotClassifier:
    """Determines whether a frame uses the standard broadcast rally camera."""

    def __init__(self, config: CourtVisionConfig) -> None:
        self.config = config
        self._model = None
        self._available = False
        self._try_load()

    def _try_load(self) -> None:
        weights_path = resolve_weights_path(self.config.models.shot_classifier.weights)
        if not weights_path.exists():
            logger.warning(
                "Shot classifier weights missing at %s — using heuristic fallback. %s",
                weights_path,
                _weights_hint(weights_path),
            )
            self._available = False
            return
        try:
            from ultralytics import YOLO

            self._model = YOLO(str(weights_path))
            self._available = True
        except Exception as exc:
            logger.warning("Failed to load shot classifier: %s", exc)
            self._available = False

    @property
    def is_available(self) -> bool:
        return self._available

    def is_rally_camera(self, frame: npt.NDArray[np.uint8]) -> tuple[bool, float]:
        """Return (is_rally_camera, confidence)."""
        threshold = self.config.models.shot_classifier.rally_camera_threshold

        if self._available and self._model is not None:
            results = self._model(frame, verbose=False)
            if results and results[0].probs is not None:
                conf = float(results[0].probs.top1conf)
                return conf >= threshold, conf

        return self._heuristic(frame, threshold)

    def _heuristic(
        self,
        frame: npt.NDArray[np.uint8],
        threshold: float,
    ) -> tuple[bool, float]:
        """Fallback: elevated baseline broadcasts have green court in lower half."""
        h, w = frame.shape[:2]
        roi = frame[int(h * 0.4) :, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (30, 40, 40), (85, 255, 255))
        ratio = float(np.count_nonzero(green)) / green.size
        conf = min(1.0, ratio * 2.5)
        return conf >= threshold, conf


def _weights_hint(path: Path) -> str:
    return (
        "Train a rally-camera classifier elsewhere and place weights at the configured path."
    )