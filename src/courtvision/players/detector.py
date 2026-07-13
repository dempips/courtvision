"""Ultralytics YOLO person detection."""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt
import supervision as sv

from courtvision.config import CourtVisionConfig
from courtvision.device import device_label, resolve_device
from courtvision.models import Detection

logger = logging.getLogger(__name__)


class PersonDetector:
    """YOLO-based person detector."""

    def __init__(self, config: CourtVisionConfig) -> None:
        self.config = config
        self.device = resolve_device()
        cfg = config.models.person_detector
        from ultralytics import YOLO

        self._model = YOLO(cfg.weights)
        self._confidence = cfg.confidence
        self._iou = cfg.iou
        self._classes = cfg.classes

    def detect(self, frame: npt.NDArray[np.uint8]) -> list[Detection]:
        results = self._model.predict(
            frame,
            conf=self._confidence,
            iou=self._iou,
            classes=self._classes,
            verbose=False,
            device=device_label(self.device),
        )
        if not results:
            return []

        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []

        detections: list[Detection] = []
        for box in r.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            detections.append(
                Detection(
                    bbox_xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                    confidence=float(box.conf[0]),
                    class_id=int(box.cls[0]),
                )
            )
        return detections

    def detect_sv(self, frame: npt.NDArray[np.uint8]) -> sv.Detections:
        """Return supervision Detections for tracker integration."""
        results = self._model.predict(
            frame,
            conf=self._confidence,
            iou=self._iou,
            classes=self._classes,
            verbose=False,
            device=device_label(self.device),
        )
        if not results:
            return sv.Detections.empty()
        return sv.Detections.from_ultralytics(results[0])