"""Configuration loading via pydantic-settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "config" / "default.yaml"


class PersonDetectorConfig(BaseModel):
    weights: str = "yolov8n.pt"
    confidence: float = 0.4
    iou: float = 0.5
    classes: list[int] = Field(default_factory=lambda: [0])


class CourtKeypointsConfig(BaseModel):
    weights: str = "weights/court_keypoints.pt"
    confidence: float = 0.5
    min_keypoints: int = 8
    min_confidence: float = 0.3


class BallTrackNetConfig(BaseModel):
    weights: str = "weights/tracknet.pt"
    confidence: float = 0.3
    input_size: list[int] = Field(default_factory=lambda: [640, 360])


class PoseConfig(BaseModel):
    enabled: bool = True
    weights: str = "weights/tennis-pose.pt"
    confidence: float = 0.25
    interval: int = 1
    imgsz: int = 1280
    min_match_iou: float = 0.15


class ShotClassifierConfig(BaseModel):
    weights: str = "weights/shot_classifier.pt"
    confidence: float = 0.5
    rally_camera_threshold: float = 0.5


class ModelsConfig(BaseModel):
    person_detector: PersonDetectorConfig = Field(default_factory=PersonDetectorConfig)
    court_keypoints: CourtKeypointsConfig = Field(default_factory=CourtKeypointsConfig)
    ball_tracknet: BallTrackNetConfig = Field(default_factory=BallTrackNetConfig)
    pose: PoseConfig = Field(default_factory=PoseConfig)
    shot_classifier: ShotClassifierConfig = Field(default_factory=ShotClassifierConfig)


class ScheduleConfig(BaseModel):
    ball: int = 1
    player_detection: int = 3
    court_keypoints: int = 45
    scoreboard_ocr: int = 90
    shot_classifier: int = 1
    camera_motion_threshold: float = 0.02
    camera_motion_downscale: float = 0.25


class CourtConfig(BaseModel):
    length_m: float = 23.77
    width_m: float = 10.97
    playable_margin_m: float = 1.0


class PlayersConfig(BaseModel):
    max_tracks: int = 20
    min_track_length: int = 8
    court_half_split_x: float = 11.885
    min_displacement_px: float = 24.0
    min_recent_displacement_px: float = 10.0
    displacement_window: int = 20
    min_vertical_separation_px: float = 80.0
    identity_anchor_ema: float = 0.92
    near_zone_ratio: float = 0.42
    far_zone_ratio: float = 0.58
    edge_margin_ratio: float = 0.08
    min_bbox_height_px: float = 70.0
    far_side_motion_multiplier: float = 1.35


class BallConfig(BaseModel):
    max_gap_frames: int = 10
    smoothing_window: int = 7
    smoothing_polyorder: int = 2
    bounce_min_confidence: float = 0.2
    display_lead: float = 0.35


class EventsConfig(BaseModel):
    direction_change_threshold_deg: float = 45.0
    min_shot_interval_frames: int = 5
    # Max ball-to-player distance for shot attribution, as multiple of bbox height.
    max_attribution_bbox_ratio: float = 1.5


class MetricsConfig(BaseModel):
    speed_smoothing_window: int = 3
    heatmap_bins: list[int] = Field(default_factory=lambda: [46, 22])
    recovery_centre: list[float] = Field(default_factory=lambda: [11.885, 5.485])


class ScoreInitialConfig(BaseModel):
    p1_points: int = 0
    p2_points: int = 0
    p1_games: int = 0
    p2_games: int = 0
    p1_sets: int = 0
    p2_sets: int = 0
    server: int = 1
    is_tiebreak: bool = False


class ScoreConfig(BaseModel):
    initial: ScoreInitialConfig = Field(default_factory=ScoreInitialConfig)


class OddsConfig(BaseModel):
    best_of: int = 3
    p1_serve_win: float = 0.65
    p2_serve_win: float = 0.60


class VideoConfig(BaseModel):
    output_fps: float | None = None
    minimap_size: list[int] = Field(default_factory=lambda: [200, 120])
    minimap_margin: int = 10
    draw_pose_skeleton: bool = False
    draw_ball_trail: bool = False
    ball_trail_max_gap_px: float = 80.0
    ball_trail_length: int = 20
    pose_draw_min_conf: float = 0.25


class AnalyzerConfig(BaseModel):
    max_frames: int | None = None
    write_annotated: bool = True
    write_json_report: bool = True


class CourtVisionConfig(BaseModel):
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    court: CourtConfig = Field(default_factory=CourtConfig)
    players: PlayersConfig = Field(default_factory=PlayersConfig)
    ball: BallConfig = Field(default_factory=BallConfig)
    events: EventsConfig = Field(default_factory=EventsConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    score: ScoreConfig = Field(default_factory=ScoreConfig)
    odds: OddsConfig = Field(default_factory=OddsConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    analyzer: AnalyzerConfig = Field(default_factory=AnalyzerConfig)


class Settings(BaseSettings):
    """Environment-overridable settings wrapper."""

    model_config = SettingsConfigDict(
        env_prefix="COURTVISION_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    config_path: Path = DEFAULT_CONFIG_PATH


def load_config(config_path: Path | None = None) -> CourtVisionConfig:
    """Load configuration from YAML with optional path override."""
    path = config_path or DEFAULT_CONFIG_PATH
    if not path.exists():
        return CourtVisionConfig()

    with path.open() as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    return CourtVisionConfig.model_validate(raw)


def resolve_weights_path(weights: str) -> Path:
    """Resolve a weights path relative to project root."""
    p = Path(weights)
    if p.is_absolute():
        return p
    return PACKAGE_ROOT / weights