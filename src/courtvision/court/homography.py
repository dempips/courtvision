"""Pixel <-> real court coordinate homography."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from courtvision.config import CourtVisionConfig
from courtvision.court.keypoints import CANONICAL_COURT_KEYPOINTS_M, KeypointDetection
from courtvision.models import HomographyResult, Point2D


class CourtHomography:
    """Maps detected keypoints to canonical court coordinates using RANSAC homography."""

    def __init__(self, config: CourtVisionConfig) -> None:
        self.config = config
        self._matrix: npt.NDArray[np.float64] | None = None
        self._matrix_inv: npt.NDArray[np.float64] | None = None
        self._is_stale = False
        self._last_valid_count = 0

    @property
    def matrix(self) -> npt.NDArray[np.float64] | None:
        return self._matrix

    @property
    def is_stale(self) -> bool:
        return self._is_stale

    def update(self, detection: KeypointDetection | None) -> HomographyResult:
        """Compute or refresh homography from keypoint detection."""
        cfg = self.config.models.court_keypoints
        min_kpts = cfg.min_keypoints
        min_conf = cfg.min_confidence

        if detection is None:
            self._is_stale = True
            return HomographyResult(
                matrix=self._matrix,
                is_valid=self._matrix is not None,
                is_stale=True,
                keypoint_count=0,
            )

        mask = detection.confidences >= min_conf
        src = detection.points_px[mask]
        count = len(src)

        if count < min_kpts:
            self._is_stale = True
            return HomographyResult(
                matrix=self._matrix,
                is_valid=self._matrix is not None,
                is_stale=True,
                keypoint_count=count,
            )

        dst = CANONICAL_COURT_KEYPOINTS_M[mask[: len(CANONICAL_COURT_KEYPOINTS_M)]]
        if len(dst) != len(src):
            n = min(len(src), len(CANONICAL_COURT_KEYPOINTS_M))
            src = src[:n]
            dst = CANONICAL_COURT_KEYPOINTS_M[:n]

        matrix, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if matrix is not None:
            self._matrix = matrix.astype(np.float64)
            self._matrix_inv = np.linalg.inv(self._matrix)
            self._is_stale = False
            self._last_valid_count = count

        return HomographyResult(
            matrix=self._matrix,
            is_valid=self._matrix is not None,
            is_stale=self._is_stale,
            keypoint_count=self._last_valid_count,
        )

    def invalidate(self) -> None:
        self._is_stale = True

    def to_court(
        self,
        points_px: npt.NDArray[np.float64] | list[tuple[float, float]],
    ) -> npt.NDArray[np.float64]:
        """Map pixel coordinates to court metres."""
        if self._matrix is None:
            raise RuntimeError("Homography not available")

        pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self._matrix)
        return transformed.reshape(-1, 2)

    def to_pixel(
        self,
        points_m: npt.NDArray[np.float64] | list[tuple[float, float]],
    ) -> npt.NDArray[np.float64]:
        """Map court metres to pixel coordinates."""
        if self._matrix_inv is None:
            if self._matrix is None:
                raise RuntimeError("Homography not available")
            self._matrix_inv = np.linalg.inv(self._matrix)

        pts = np.asarray(points_m, dtype=np.float64).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self._matrix_inv)
        return transformed.reshape(-1, 2)

    def point_to_court(self, point: Point2D) -> Point2D | None:
        if self._matrix is None:
            return None
        result = self.to_court([(point.x, point.y)])
        return Point2D(x=float(result[0, 0]), y=float(result[0, 1]))