"""Homography round-trip accuracy tests."""

from __future__ import annotations

import numpy as np

from courtvision.config import load_config
from courtvision.court.homography import CourtHomography
from courtvision.court.keypoints import KeypointDetection


def test_homography_round_trip() -> None:
    config = load_config()
    homography = CourtHomography(config)

    h, w = 720, 1280
    src_pts = np.array(
        [
            [w * 0.15, h * 0.12],
            [w * 0.5, h * 0.10],
            [w * 0.85, h * 0.12],
            [w * 0.15, h * 0.45],
            [w * 0.5, h * 0.45],
            [w * 0.85, h * 0.45],
            [w * 0.15, h * 0.88],
            [w * 0.5, h * 0.90],
            [w * 0.85, h * 0.88],
            [w * 0.35, h * 0.12],
            [w * 0.65, h * 0.12],
            [w * 0.35, h * 0.88],
            [w * 0.65, h * 0.88],
            [w * 0.5, h * 0.45],
        ],
        dtype=np.float64,
    )
    confidences = np.full(len(src_pts), 0.9)

    detection = KeypointDetection(points_px=src_pts, confidences=confidences)
    result = homography.update(detection)
    assert result.is_valid
    assert not result.is_stale

    court_pts = homography.to_court(src_pts)
    back_px = homography.to_pixel(court_pts)

    error = np.linalg.norm(back_px - src_pts, axis=1)
    assert np.mean(error) < 2.0
    assert np.max(error) < 5.0


def test_homography_staleness_on_insufficient_keypoints() -> None:
    config = load_config()
    homography = CourtHomography(config)

    src_pts = np.array([[100.0, 100.0], [200.0, 200.0]], dtype=np.float64)
    confidences = np.array([0.9, 0.9])
    detection = KeypointDetection(points_px=src_pts, confidences=confidences)

    result = homography.update(detection)
    assert result.is_stale
    assert not result.is_valid