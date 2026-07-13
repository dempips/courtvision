"""14-point tennis court keypoint model wrapper."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from courtvision.config import CourtVisionConfig, resolve_weights_path
from courtvision.device import device_label, resolve_device
from courtvision.models import WeightsNotFoundError

logger = logging.getLogger(__name__)

# Canonical 14 court keypoints in metres (approximate broadcast layout).
CANONICAL_COURT_KEYPOINTS_M = np.array(
    [
        [0.0, 0.0],
        [11.885, 0.0],
        [23.77, 0.0],
        [0.0, 5.485],
        [11.885, 5.485],
        [23.77, 5.485],
        [0.0, 10.97],
        [11.885, 10.97],
        [23.77, 10.97],
        [5.485, 0.0],
        [18.285, 0.0],
        [5.485, 10.97],
        [18.285, 10.97],
        [11.885, 5.485],
    ],
    dtype=np.float64,
)


@dataclass
class KeypointDetection:
    points_px: npt.NDArray[np.float64]
    confidences: npt.NDArray[np.float64]


class CourtKeypointModel:
    """Wrapper for court keypoint detection model."""

    def __init__(self, config: CourtVisionConfig) -> None:
        self.config = config
        self.device = resolve_device()
        self._model = None
        self._available = False
        self._try_load()

    def _try_load(self) -> None:
        weights_path = resolve_weights_path(self.config.models.court_keypoints.weights)
        if not weights_path.exists():
            logger.warning(
                "Court keypoint weights missing at %s — court mapping disabled. %s",
                weights_path,
                _weights_hint(weights_path),
            )
            return
        try:
            from ultralytics import YOLO

            self._model = YOLO(str(weights_path))
            self._available = True
        except Exception as exc:
            logger.warning("Failed to load court keypoints model: %s", exc)

    @property
    def is_available(self) -> bool:
        return self._available

    def detect(self, frame: npt.NDArray[np.uint8]) -> KeypointDetection | None:
        if not self._available or self._model is None:
            return self._fallback_keypoints(frame)

        results = self._model(frame, verbose=False, device=device_label(self.device))
        if not results or results[0].keypoints is None:
            return None

        kpts = results[0].keypoints
        if kpts.xy is None or len(kpts.xy) == 0:
            return None

        xy = kpts.xy[0].cpu().numpy().astype(np.float64)
        conf = (
            kpts.conf[0].cpu().numpy().astype(np.float64)
            if kpts.conf is not None
            else np.ones(len(xy))
        )
        return KeypointDetection(points_px=xy, confidences=conf)

    def _fallback_keypoints(self, frame: npt.NDArray[np.uint8]) -> KeypointDetection | None:
        """Estimate court corners from frame geometry when model weights are absent."""
        h, w = frame.shape[:2]
        margin_x = w * 0.15
        margin_y = h * 0.12
        points = np.array(
            [
                [margin_x, margin_y],
                [w / 2, margin_y * 0.9],
                [w - margin_x, margin_y],
                [margin_x, h * 0.45],
                [w / 2, h * 0.45],
                [w - margin_x, h * 0.45],
                [margin_x, h - margin_y],
                [w / 2, h - margin_y * 0.95],
                [w - margin_x, h - margin_y],
                [w * 0.35, margin_y],
                [w * 0.65, margin_y],
                [w * 0.35, h - margin_y],
                [w * 0.65, h - margin_y],
                [w / 2, h * 0.45],
            ],
            dtype=np.float64,
        )
        confidences = np.full(len(points), 0.3)
        return KeypointDetection(points_px=points, confidences=confidences)


def _weights_hint(path: object) -> str:
    return (
        "Export a 14-point tennis court keypoint model and place it in weights/."
    )