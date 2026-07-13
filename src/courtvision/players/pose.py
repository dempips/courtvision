"""YOLOv8 pose estimation for player skeletons and stroke hints."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from courtvision.config import CourtVisionConfig, resolve_weights_path
from courtvision.device import device_label, resolve_device

logger = logging.getLogger(__name__)

# COCO skeleton edges for visualization.
COCO_SKELETON: list[tuple[int, int]] = [
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]


class _PoseTarget(Protocol):
    pose_keypoints: list[tuple[float, float, float]]
    stroke: str | None


def box_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _player_bbox(player: _PoseTarget) -> tuple[float, float, float, float]:
    if hasattr(player, "bbox_xyxy"):
        return player.bbox_xyxy  # type: ignore[attr-defined]
    return player.bbox  # type: ignore[attr-defined]


class PoseEstimator:
    """Full-frame YOLO-pose with bbox matching (crop inference fails on broadcast)."""

    def __init__(self, config: CourtVisionConfig) -> None:
        self.config = config
        self.device = resolve_device()
        self._interval = config.models.pose.interval
        self._conf = config.models.pose.confidence
        self._imgsz = config.models.pose.imgsz
        self._min_iou = config.models.pose.min_match_iou
        self._model = None
        self._cache: dict[int, tuple[list[tuple[float, float, float]], str | None]] = {}
        self._label_cache: dict[str, tuple[list[tuple[float, float, float]], str | None]] = {}
        self._try_load()

    def _try_load(self) -> None:
        if not self.config.models.pose.enabled:
            return
        try:
            from ultralytics import YOLO

            weights_path = resolve_weights_path(self.config.models.pose.weights)
            if not weights_path.exists():
                fallback = "yolov8s-pose.pt"
                logger.warning(
                    "Pose weights missing at %s — falling back to %s",
                    weights_path,
                    fallback,
                )
                weights_path = Path(fallback)
            self._model = YOLO(str(weights_path))
            logger.info("Loaded pose model from %s", weights_path)
        except Exception as exc:
            logger.warning("Failed to load pose model: %s", exc)

    @property
    def is_available(self) -> bool:
        return self._model is not None

    def attach_to_players(
        self,
        frame: npt.NDArray[np.uint8],
        players: list[_PoseTarget],
        frame_index: int,
        track_ids: list[int] | None = None,
        labels: list[str] | None = None,
    ) -> None:
        """Run pose on full frame and assign keypoints to tracked players."""
        if not self.is_available or not players:
            return

        if frame_index % self._interval != 0:
            for i, player in enumerate(players):
                if track_ids and i < len(track_ids) and track_ids[i] in self._cache:
                    kpts, stroke = self._cache[track_ids[i]]
                    player.pose_keypoints = list(kpts)
                    player.stroke = stroke
                elif labels and i < len(labels) and labels[i] in self._label_cache:
                    kpts, stroke = self._label_cache[labels[i]]
                    player.pose_keypoints = list(kpts)
                    player.stroke = stroke
            return

        detections = self._infer_full_frame(frame)
        used: set[int] = set()

        for i, player in enumerate(players):
            bbox = _player_bbox(player)
            best_idx = -1
            best_iou = self._min_iou
            for j, (det_box, kpts, stroke) in enumerate(detections):
                if j in used:
                    continue
                iou = box_iou(bbox, det_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = j

            if best_idx < 0:
                continue

            used.add(best_idx)
            _, kpts, stroke = detections[best_idx]
            player.pose_keypoints = list(kpts)
            player.stroke = None

            if track_ids and i < len(track_ids):
                self._cache[track_ids[i]] = (list(kpts), stroke)
            if labels and i < len(labels):
                self._label_cache[labels[i]] = (list(kpts), stroke)

    def _infer_full_frame(
        self,
        frame: npt.NDArray[np.uint8],
    ) -> list[tuple[tuple[float, float, float, float], list[tuple[float, float, float]], str | None]]:
        assert self._model is not None
        try:
            from cvlive.inference_lock import INFERENCE_LOCK

            ctx = INFERENCE_LOCK
        except ImportError:
            from contextlib import nullcontext

            ctx = nullcontext()

        with ctx:
            results = self._model.predict(
                frame,
                verbose=False,
                conf=self._conf,
                imgsz=self._imgsz,
                device=device_label(self.device),
            )
        if not results or results[0].keypoints is None or results[0].boxes is None:
            return []

        out: list[tuple[tuple[float, float, float, float], list[tuple[float, float, float]], str | None]] = []
        boxes = results[0].boxes.xyxy.tolist()
        kpts_data = results[0].keypoints.data
        if kpts_data is None:
            return []

        for box, kpts in zip(boxes, kpts_data.tolist()):
            pts = [(float(x), float(y), float(c)) for x, y, c in kpts]
            out.append(
                (
                    (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    pts,
                    self._stroke_heuristic(pts),
                )
            )
        return out

    @staticmethod
    def _stroke_heuristic(kpts: list[tuple[float, float, float]]) -> str | None:
        if len(kpts) < 11:
            return None
        lw, rw = kpts[9], kpts[10]
        if lw[2] < 0.3 and rw[2] < 0.3:
            return None
        if lw[2] > rw[2]:
            return "forehand" if lw[0] > kpts[5][0] else "backhand"
        return "forehand" if rw[0] < kpts[6][0] else "backhand"

    def estimate(
        self,
        frame: npt.NDArray[np.uint8],
        bbox_xyxy: tuple[float, float, float, float],
    ) -> tuple[list[tuple[float, float, float]], str | None]:
        """Legacy single-box API — prefer attach_to_players."""
        if not self.is_available:
            return [], None

        detections = self._infer_full_frame(frame)
        best_iou = self._min_iou
        best: list[tuple[float, float, float]] = []
        best_stroke: str | None = None
        for det_box, kpts, stroke in detections:
            iou = box_iou(bbox_xyxy, det_box)
            if iou > best_iou:
                best_iou = iou
                best = kpts
                best_stroke = stroke
        return best, best_stroke