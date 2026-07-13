"""Shared pose skeleton drawing utilities."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from courtvision.players.pose import COCO_SKELETON


def _point_valid(
    x: float,
    y: float,
    conf: float,
    min_conf: float,
    bbox: tuple[float, float, float, float] | None,
) -> bool:
    if conf < min_conf or x <= 1 or y <= 1:
        return False
    if bbox is None:
        return True
    x1, y1, x2, y2 = bbox
    pad_x = (x2 - x1) * 0.15
    pad_y = (y2 - y1) * 0.15
    return (x1 - pad_x) <= x <= (x2 + pad_x) and (y1 - pad_y) <= y <= (y2 + pad_y)


def draw_pose_skeleton(
    frame: npt.NDArray[np.uint8],
    keypoints: list[tuple[float, float, float]],
    color: tuple[int, int, int] = (255, 200, 0),
    min_conf: float = 0.5,
    bbox: tuple[float, float, float, float] | None = None,
    max_segment_px: float = 250.0,
) -> None:
    if not keypoints:
        return

    for i, j in COCO_SKELETON:
        if i >= len(keypoints) or j >= len(keypoints):
            continue
        x1, y1, c1 = keypoints[i]
        x2, y2, c2 = keypoints[j]
        if not _point_valid(x1, y1, c1, min_conf, bbox):
            continue
        if not _point_valid(x2, y2, c2, min_conf, bbox):
            continue
        if float(np.hypot(x2 - x1, y2 - y1)) > max_segment_px:
            continue
        cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

    for x, y, c in keypoints:
        if not _point_valid(x, y, c, min_conf, bbox):
            continue
        cv2.circle(frame, (int(x), int(y)), 3, color, -1)