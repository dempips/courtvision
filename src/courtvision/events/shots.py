"""Trajectory direction-change shot detection with player attribution."""

from __future__ import annotations

import math

from courtvision.ball.trajectory import BallTrajectory
from courtvision.config import EventsConfig
from courtvision.models import Point2D, ShotEvent, TrackedPlayer

LABEL_TO_PLAYER_ID = {"A": 1, "B": 2}


class ShotDetector:
    """Detect shots from ball trajectory direction changes."""

    def __init__(self, config: EventsConfig) -> None:
        self.config = config
        self._last_shot_frame = -999

    def detect(
        self,
        frame_index: int,
        trajectory: BallTrajectory,
        players: list[TrackedPlayer],
    ) -> list[ShotEvent]:
        obs = trajectory.state.observations
        if len(obs) < 3:
            return []

        idx = len(obs) - 1
        if obs[idx].frame_index != frame_index:
            return []

        if frame_index - self._last_shot_frame < self.config.min_shot_interval_frames:
            return []

        p0 = obs[idx - 2].pixel_position
        p1 = obs[idx - 1].pixel_position
        p2 = obs[idx].pixel_position
        if not (p0 and p1 and p2):
            return []

        angle = _angle_change(p0, p1, p2)
        if angle < self.config.direction_change_threshold_deg:
            return []

        nearest = _nearest_player(p1, players)
        if nearest is None:
            return []

        # Only attribute the shot if the ball changed direction near a player;
        # distant direction changes are bounces or tracking noise.
        bbox_h = max(1.0, nearest.bbox_xyxy[3] - nearest.bbox_xyxy[1])
        max_dist = bbox_h * self.config.max_attribution_bbox_ratio
        dist = math.hypot(
            p1.x - nearest.pixel_position.x,
            p1.y - nearest.pixel_position.y,
        )
        if dist > max_dist:
            return []

        player_id = LABEL_TO_PLAYER_ID.get(nearest.label or "", nearest.track_id)
        self._last_shot_frame = frame_index
        court_pos = obs[idx - 1].court_position
        return [
            ShotEvent(
                frame_index=frame_index,
                player_id=player_id,
                pixel_position=p1,
                court_position=court_pos,
                direction_deg=angle,
            )
        ]


def _angle_change(p0: Point2D, p1: Point2D, p2: Point2D) -> float:
    v1 = (p1.x - p0.x, p1.y - p0.y)
    v2 = (p2.x - p1.x, p2.y - p1.y)
    mag1 = math.hypot(v1[0], v1[1])
    mag2 = math.hypot(v2[0], v2[1])
    if mag1 < 1e-6 or mag2 < 1e-6:
        return 0.0
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    cos_a = max(-1.0, min(1.0, dot / (mag1 * mag2)))
    return math.degrees(math.acos(cos_a))


def _nearest_player(point: Point2D, players: list[TrackedPlayer]) -> TrackedPlayer | None:
    if not players:
        return None
    best = min(
        players,
        key=lambda p: math.hypot(
            point.x - p.pixel_position.x,
            point.y - p.pixel_position.y,
        ),
    )
    return best