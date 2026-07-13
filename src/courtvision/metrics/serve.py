"""Serve speed estimate from contact to first bounce in court coordinates.

Speed from a single elevated baseline camera is only reliable for the
serve contact -> first bounce segment where the ball path is approximately
planar relative to the court surface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from courtvision.ball.trajectory import BallTrajectory
from courtvision.models import BounceEvent, Point2D


@dataclass
class ServeSpeedEstimator:
    """Estimate serve speed from ball trajectory between contact and first bounce."""

    fps: float
    _serve_contact: Point2D | None = field(default=None, repr=False)
    _serve_frame: int = field(default=-1, repr=False)
    _server_id: int = field(default=1, repr=False)
    _last_bounce_frame: int = field(default=-1, repr=False)
    serve_speeds: dict[int, list[float]] = field(default_factory=lambda: {1: [], 2: []})

    # Serve speeds outside this window (m/s) are projection artefacts.
    MIN_SPEED_MPS = 15.0
    MAX_SPEED_MPS = 70.0

    def observe_shot(
        self,
        frame_index: int,
        court_pos: Point2D | None,
        player_id: int = 1,
    ) -> None:
        if court_pos is not None:
            self._serve_contact = court_pos
            self._serve_frame = frame_index
            self._server_id = player_id

    def observe_bounce(self, bounce: BounceEvent, server_id: int | None = None) -> float | None:
        if bounce.frame_index <= self._last_bounce_frame:
            return None
        self._last_bounce_frame = bounce.frame_index

        if self._serve_contact is None or bounce.court_position is None:
            return None

        dt = (bounce.frame_index - self._serve_frame) / self.fps
        if dt <= 0:
            return None

        dist = math.hypot(
            bounce.court_position.x - self._serve_contact.x,
            bounce.court_position.y - self._serve_contact.y,
        )
        speed = dist / dt
        self._serve_contact = None
        if not (self.MIN_SPEED_MPS <= speed <= self.MAX_SPEED_MPS):
            return None
        pid = server_id if server_id is not None else self._server_id
        self.serve_speeds.setdefault(pid, []).append(speed)
        return speed

    def update_from_trajectory(self, trajectory: BallTrajectory) -> None:
        bounces = trajectory.latest_bounces()
        if bounces:
            self.observe_bounce(bounces[-1])