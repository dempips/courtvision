"""Ball trajectory interpolation and bounce detection tests."""

from __future__ import annotations

import numpy as np
import pytest

from courtvision.ball.trajectory import BallTrajectory
from courtvision.config import BallConfig
from courtvision.models import BallObservation, Point2D


def test_gap_interpolation() -> None:
    traj = BallTrajectory(BallConfig(max_gap_frames=5, smoothing_window=5, smoothing_polyorder=2))
    traj.add_observation(
        BallObservation(0, Point2D(100, 100), None, 0.9),
    )
    traj.add_observation(
        BallObservation(3, Point2D(200, 100), None, 0.9),
    )
    frames = [o.frame_index for o in traj.state.observations]
    assert 1 in frames
    assert 2 in frames


def test_bounce_detection_on_synthetic_parabola() -> None:
    traj = BallTrajectory(BallConfig(max_gap_frames=10, smoothing_window=5, smoothing_polyorder=2))

    apex_y = 200.0
    for i in range(20):
        t = i / 19
        x = 100 + t * 200
        y = apex_y + 80 * (t - 0.5) ** 2 * 4
        traj.add_observation(
            BallObservation(i, Point2D(x, y), None, 0.8),
        )

    bounces = traj.latest_bounces()
    assert len(bounces) >= 1
    apex_frame = min(range(20), key=lambda i: traj.state.smoothed_pixel[i].y)  # type: ignore[union-attr]
    bounce_frames = [b.frame_index for b in bounces]
    assert any(abs(bf - apex_frame) <= 3 for bf in bounce_frames)


def test_smoothing_preserves_endpoints_approximately() -> None:
    traj = BallTrajectory(BallConfig(smoothing_window=5, smoothing_polyorder=2))
    for i in range(10):
        traj.add_observation(BallObservation(i, Point2D(float(i * 10), 300.0), None, 0.9))

    first = traj.state.smoothed_pixel[0]
    last = traj.state.smoothed_pixel[-1]
    assert first is not None and last is not None
    assert first.x == pytest.approx(0.0, abs=5.0)
    assert last.x == pytest.approx(90.0, abs=5.0)