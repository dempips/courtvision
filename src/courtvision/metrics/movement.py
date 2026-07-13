"""Per-player movement metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from courtvision.config import CourtVisionConfig
from courtvision.models import PlayerMetrics, Point2D, TrackedPlayer


LABEL_TO_PLAYER_ID = {"A": 1, "B": 2}

# Elite sprint speed is ~12 m/s; anything above this is a track switch or
# homography glitch, not real player movement.
MAX_PLAUSIBLE_SPEED_MPS = 12.0

# If a player is unseen for longer than this, don't bridge the gap with a
# straight-line distance/speed sample.
MAX_GAP_SECONDS = 1.0


@dataclass
class MovementTracker:
    """Accumulate speed, distance, coverage, and recovery metrics."""

    config: CourtVisionConfig
    fps: float
    _prev_positions: dict[int, Point2D] = field(default_factory=dict)
    _prev_frames: dict[int, int] = field(default_factory=dict)
    _speeds: dict[int, list[float]] = field(default_factory=dict)
    _distances: dict[int, float] = field(default_factory=dict)
    _heatmaps: dict[int, npt.NDArray[np.float64]] = field(default_factory=dict)
    _recovery_count: dict[int, int] = field(default_factory=dict)
    _was_far: dict[int, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        bins = self.config.metrics.heatmap_bins
        for pid in (1, 2):
            self._heatmaps[pid] = np.zeros((bins[1], bins[0]), dtype=np.float64)

    def update(self, players: list[TrackedPlayer], frame_index: int) -> None:
        centre = Point2D(
            x=self.config.metrics.recovery_centre[0],
            y=self.config.metrics.recovery_centre[1],
        )
        recovery_radius = 2.0

        for player in players:
            pid = LABEL_TO_PLAYER_ID.get(player.label or "")
            if pid is None or player.court_position is None:
                continue

            pos = player.court_position
            self._update_heatmap(pid, pos)

            prev_frame = self._prev_frames.get(pid)
            if pid in self._prev_positions and prev_frame is not None:
                dt = (frame_index - prev_frame) / self.fps
                if 0 < dt <= MAX_GAP_SECONDS:
                    prev = self._prev_positions[pid]
                    dist = math.hypot(pos.x - prev.x, pos.y - prev.y)
                    speed = dist / dt
                    if speed <= MAX_PLAUSIBLE_SPEED_MPS:
                        self._distances[pid] = self._distances.get(pid, 0.0) + dist
                        self._speeds.setdefault(pid, []).append(speed)

            self._prev_positions[pid] = pos
            self._prev_frames[pid] = frame_index

            dist_centre = math.hypot(pos.x - centre.x, pos.y - centre.y)
            was_far = self._was_far.get(pid, False)
            if dist_centre > recovery_radius:
                self._was_far[pid] = True
            elif was_far and dist_centre <= recovery_radius:
                self._recovery_count[pid] = self._recovery_count.get(pid, 0) + 1
                self._was_far[pid] = False

    def _update_heatmap(self, player_id: int, pos: Point2D) -> None:
        court = self.config.court
        bins = self.config.metrics.heatmap_bins
        if player_id not in self._heatmaps:
            self._heatmaps[player_id] = np.zeros((bins[1], bins[0]), dtype=np.float64)

        hx = int(pos.x / court.length_m * (bins[0] - 1))
        hy = int(pos.y / court.width_m * (bins[1] - 1))
        hx = max(0, min(bins[0] - 1, hx))
        hy = max(0, min(bins[1] - 1, hy))
        self._heatmaps[player_id][hy, hx] += 1.0

    def build_metrics(self) -> dict[int, PlayerMetrics]:
        result: dict[int, PlayerMetrics] = {}
        for pid in set(list(self._distances.keys()) + list(self._heatmaps.keys())):
            speeds = self._speeds.get(pid, [])
            result[pid] = PlayerMetrics(
                player_id=pid,
                total_distance_m=self._distances.get(pid, 0.0),
                avg_speed_mps=float(np.mean(speeds)) if speeds else 0.0,
                top_speed_mps=float(np.max(speeds)) if speeds else 0.0,
                recovery_events=self._recovery_count.get(pid, 0),
                coverage_heatmap=self._heatmaps.get(pid),
            )
        return result