"""Shared data models for inter-module communication."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import numpy.typing as npt


class WeightsNotFoundError(FileNotFoundError):
    """Raised when expected model weights are missing."""

    def __init__(self, path: str, hint: str) -> None:
        self.path = path
        self.hint = hint
        super().__init__(
            f"Weights not found at '{path}'. {hint}"
        )


@dataclass(frozen=True)
class Point2D:
    x: float
    y: float


@dataclass(frozen=True)
class Detection:
    """A single bounding-box detection."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0


@dataclass
class TrackedPlayer:
    """A tracked person reduced to a tennis player candidate."""

    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    pixel_position: Point2D
    court_position: Point2D | None = None
    track_length: int = 1
    pose_keypoints: list[tuple[float, float, float]] = field(default_factory=list)
    stroke: str | None = None
    label: str | None = None


@dataclass(frozen=True)
class BallObservation:
    """Per-frame ball position observation."""

    frame_index: int
    pixel_position: Point2D | None
    court_position: Point2D | None
    confidence: float


@dataclass(frozen=True)
class BounceEvent:
    """Detected ball bounce."""

    frame_index: int
    pixel_position: Point2D
    court_position: Point2D | None


@dataclass(frozen=True)
class ShotEvent:
    """Detected shot attributed to a player."""

    frame_index: int
    player_id: int
    pixel_position: Point2D | None
    court_position: Point2D | None
    direction_deg: float


@dataclass
class ScoreState:
    """Current match score state."""

    p1_points: int = 0
    p2_points: int = 0
    p1_games: int = 0
    p2_games: int = 0
    p1_sets: int = 0
    p2_sets: int = 0
    server: int = 1  # 1 or 2
    is_tiebreak: bool = False

    def copy(self) -> ScoreState:
        return ScoreState(
            p1_points=self.p1_points,
            p2_points=self.p2_points,
            p1_games=self.p1_games,
            p2_games=self.p2_games,
            p1_sets=self.p1_sets,
            p2_sets=self.p2_sets,
            server=self.server,
            is_tiebreak=self.is_tiebreak,
        )


@dataclass
class HomographyResult:
    """Homography transform state for a frame."""

    matrix: npt.NDArray[np.float64] | None
    is_valid: bool
    is_stale: bool
    keypoint_count: int = 0


@dataclass
class FrameResult:
    """Aggregated per-frame analysis output."""

    frame_index: int
    is_active: bool  # rally camera frame
    players: list[TrackedPlayer] = field(default_factory=list)
    ball: BallObservation | None = None
    homography: HomographyResult | None = None
    score: ScoreState | None = None
    shot_events: list[ShotEvent] = field(default_factory=list)
    stage_timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class RallyStats:
    """Statistics for a single rally."""

    start_frame: int
    end_frame: int
    shot_count: int
    length_frames: int


@dataclass
class PlayerMetrics:
    """Accumulated movement metrics for one player."""

    player_id: int
    total_distance_m: float = 0.0
    avg_speed_mps: float = 0.0
    top_speed_mps: float = 0.0
    recovery_events: int = 0
    coverage_heatmap: npt.NDArray[np.float64] | None = None
    serve_speeds_mps: list[float] = field(default_factory=list)


@dataclass
class MatchSummary:
    """End-of-match aggregated analysis."""

    total_frames: int
    active_frames: int
    player_metrics: dict[int, PlayerMetrics]
    rally_lengths: list[int]
    rally_length_histogram: dict[int, int]
    shot_counts: dict[int, int]
    serve_speed_distribution: dict[int, list[float]]
    stage_timings_ms: dict[str, float]
    final_score: ScoreState | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ShotDirection(str, Enum):
    FOREHAND = "forehand"
    BACKHAND = "backhand"
    UNKNOWN = "unknown"