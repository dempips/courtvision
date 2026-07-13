"""Main analysis orchestration loop."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from courtvision.ball.tracknet import TrackNetModel
from courtvision.ball.trajectory import BallTrajectory
from courtvision.config import CourtVisionConfig, load_config
from courtvision.court.homography import CourtHomography
from courtvision.court.keypoints import CourtKeypointModel
from courtvision.events.rally import RallySegmenter
from courtvision.events.shots import ShotDetector
from courtvision.filtering.shot_classifier import ShotClassifier
from courtvision.io.video_reader import VideoReader
from courtvision.io.video_writer import VideoWriter
from courtvision.metrics.movement import MovementTracker
from courtvision.metrics.serve import ServeSpeedEstimator
from courtvision.models import FrameResult, MatchSummary, PlayerMetrics, ScoreState
from courtvision.pipeline.scheduler import FrameScheduler
from courtvision.players.detector import PersonDetector
from courtvision.players.player_filter import PlayerFilter
from courtvision.players.pose import PoseEstimator
from courtvision.players.tracker import PlayerTracker
from courtvision.score.ocr import ScoreboardOCR
from courtvision.viz.annotate import FrameAnnotator

logger = logging.getLogger(__name__)


@dataclass
class MatchState:
    """Accumulated match-level state."""

    active_frames: int = 0
    shot_counts: dict[int, int] = field(default_factory=dict)
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    score: ScoreState | None = None


class MatchAnalyzer:
    """Orchestrates the full per-frame analysis pipeline."""

    def __init__(
        self,
        config: CourtVisionConfig | None = None,
        score_override: ScoreState | None = None,
    ) -> None:
        self.config = config or load_config()
        self.scheduler = FrameScheduler(self.config.schedule)
        self.shot_classifier = ShotClassifier(self.config)
        self.person_detector = PersonDetector(self.config)
        self.player_tracker = PlayerTracker(self.config, self.person_detector)
        self.player_filter = PlayerFilter(self.config)
        self.pose_estimator = PoseEstimator(self.config)
        self.court_keypoints = CourtKeypointModel(self.config)
        self.homography = CourtHomography(self.config)
        self.tracknet = TrackNetModel(self.config)
        self.trajectory = BallTrajectory(self.config.ball)
        self.shot_detector = ShotDetector(self.config.events)
        self.rally_segmenter = RallySegmenter()
        self.scoreboard = ScoreboardOCR(self.config, self._initial_score(score_override))
        self.annotator = FrameAnnotator(self.config)
        self.movement: MovementTracker | None = None
        self.serve_estimator: ServeSpeedEstimator | None = None
        self.match_state = MatchState()

    def _initial_score(self, override: ScoreState | None) -> ScoreState:
        if override is not None:
            return override
        init = self.config.score.initial
        return ScoreState(
            p1_points=init.p1_points,
            p2_points=init.p2_points,
            p1_games=init.p1_games,
            p2_games=init.p2_games,
            p1_sets=init.p1_sets,
            p2_sets=init.p2_sets,
            server=init.server,
            is_tiebreak=init.is_tiebreak,
        )

    def analyze(
        self,
        video_path: str | Path,
        output_dir: str | Path | None = None,
    ) -> MatchSummary:
        output_path = Path(output_dir) if output_dir else None
        if output_path:
            output_path.mkdir(parents=True, exist_ok=True)

        timings: dict[str, float] = {}
        frame_results: list[FrameResult] = []

        with VideoReader(video_path) as reader:
            meta = reader.metadata
            self.movement = MovementTracker(self.config, meta.fps)
            self.serve_estimator = ServeSpeedEstimator(meta.fps)

            writer: VideoWriter | None = None
            if output_path and self.config.analyzer.write_annotated:
                out_video = output_path / "annotated.mp4"
                fps = self.config.video.output_fps or meta.fps
                writer = VideoWriter(out_video, meta.width, meta.height, fps)

            max_frames = self.config.analyzer.max_frames

            for frame_index, frame in reader:
                if max_frames is not None and frame_index >= max_frames:
                    break

                result = self._process_frame(frame_index, frame)
                frame_results.append(result)

                if writer is not None:
                    annotated = self.annotator.annotate(frame, result)
                    writer.write(annotated)

            if writer is not None:
                writer.close()

        self.rally_segmenter.finalize()
        summary = self._build_summary(len(frame_results), timings)

        if output_path and self.config.analyzer.write_json_report:
            self._write_report(output_path, summary)

        return summary

    def _process_frame(
        self,
        frame_index: int,
        frame: np.ndarray,
    ) -> FrameResult:
        result = FrameResult(frame_index=frame_index, is_active=False)
        tasks = self.scheduler.tasks_for_frame(frame_index, frame)

        if not tasks.shot_classifier:
            result.is_active = False
            return result

        t0 = time.perf_counter()
        is_rally, _conf = self.shot_classifier.is_rally_camera(frame)
        self._accumulate_timing("shot_classifier", time.perf_counter() - t0)
        result.stage_timings_ms["shot_classifier"] = (time.perf_counter() - t0) * 1000

        if not is_rally:
            result.is_active = False
            return result

        result.is_active = True
        self.match_state.active_frames += 1

        if tasks.court_keypoints:
            t0 = time.perf_counter()
            kpts = self.court_keypoints.detect(frame)
            hom_result = self.homography.update(kpts)
            result.homography = hom_result
            self._accumulate_timing("court_keypoints", time.perf_counter() - t0)
            result.stage_timings_ms["court_keypoints"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        tracks = self.player_tracker.update(frame, run_detection=tasks.player_detection)
        players = self.player_filter.filter_players(
            tracks, self.homography, frame.shape[0], frame.shape[1]
        )
        if self.pose_estimator.is_available:
            self.pose_estimator.attach_to_players(
                frame,
                players,
                frame_index,
                track_ids=[p.track_id for p in players],
            )
        self._accumulate_timing("player_tracking", time.perf_counter() - t0)
        result.stage_timings_ms["player_tracking"] = (time.perf_counter() - t0) * 1000
        result.players = players

        if tasks.ball:
            t0 = time.perf_counter()
            ball_obs = self.tracknet.predict(frame, frame_index)
            ball_obs = self.trajectory.add_observation(ball_obs, self.homography)
            if ball_obs.pixel_position and self.homography.matrix is not None:
                court = self.homography.point_to_court(ball_obs.pixel_position)
                ball_obs = type(ball_obs)(
                    frame_index=ball_obs.frame_index,
                    pixel_position=ball_obs.pixel_position,
                    court_position=court,
                    confidence=ball_obs.confidence,
                )
            result.ball = ball_obs
            self._accumulate_timing("ball", time.perf_counter() - t0)
            result.stage_timings_ms["ball"] = (time.perf_counter() - t0) * 1000

        if tasks.scoreboard_ocr:
            t0 = time.perf_counter()
            result.score = self.scoreboard.read(frame, frame_index)
            self.match_state.score = result.score
            self._accumulate_timing("scoreboard_ocr", time.perf_counter() - t0)
            result.stage_timings_ms["scoreboard_ocr"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        shots = self.shot_detector.detect(frame_index, self.trajectory, players)
        result.shot_events = shots
        for shot in shots:
            self.match_state.shot_counts[shot.player_id] = (
                self.match_state.shot_counts.get(shot.player_id, 0) + 1
            )
            if self.serve_estimator is not None:
                self.serve_estimator.observe_shot(
                    shot.frame_index, shot.court_position, shot.player_id
                )
        self._accumulate_timing("events", time.perf_counter() - t0)
        result.stage_timings_ms["events"] = (time.perf_counter() - t0) * 1000

        ball_visible = result.ball is not None and result.ball.pixel_position is not None
        self.rally_segmenter.update(frame_index, shots, ball_visible)

        if self.movement is not None:
            self.movement.update(players, frame_index)

        if self.serve_estimator is not None:
            self.serve_estimator.update_from_trajectory(self.trajectory)

        return result

    def _accumulate_timing(self, stage: str, seconds: float) -> None:
        ms = seconds * 1000
        self.match_state.stage_timings_ms[stage] = (
            self.match_state.stage_timings_ms.get(stage, 0.0) + ms
        )

    def _build_summary(self, total_frames: int, timings: dict[str, float]) -> MatchSummary:
        player_metrics = self.movement.build_metrics() if self.movement else {}
        rally_lengths = [r.length_frames for r in self.rally_segmenter.rallies]

        if self.serve_estimator:
            for pid, speeds in self.serve_estimator.serve_speeds.items():
                if pid in player_metrics:
                    player_metrics[pid].serve_speeds_mps = speeds
                else:
                    player_metrics[pid] = PlayerMetrics(
                        player_id=pid,
                        serve_speeds_mps=speeds,
                    )

        return MatchSummary(
            total_frames=total_frames,
            active_frames=self.match_state.active_frames,
            player_metrics=player_metrics,
            rally_lengths=rally_lengths,
            rally_length_histogram=self.rally_segmenter.length_histogram(),
            shot_counts=dict(self.match_state.shot_counts),
            serve_speed_distribution={
                pid: m.serve_speeds_mps for pid, m in player_metrics.items()
            },
            stage_timings_ms=dict(self.match_state.stage_timings_ms),
            final_score=self.match_state.score,
            metadata={"video_processed": True},
        )

    def _write_report(self, output_dir: Path, summary: MatchSummary) -> None:
        report_path = output_dir / "report.json"

        def _serialize(obj: object) -> object:
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, PlayerMetrics):
                return {
                    "player_id": obj.player_id,
                    "total_distance_m": obj.total_distance_m,
                    "avg_speed_mps": obj.avg_speed_mps,
                    "top_speed_mps": obj.top_speed_mps,
                    "recovery_events": obj.recovery_events,
                    "serve_speeds_mps": obj.serve_speeds_mps,
                }
            if isinstance(obj, ScoreState):
                return obj.__dict__
            if isinstance(obj, dict):
                return {str(k): _serialize(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_serialize(v) for v in obj]
            return obj

        payload = {
            "total_frames": summary.total_frames,
            "active_frames": summary.active_frames,
            "player_metrics": _serialize(summary.player_metrics),
            "rally_lengths": summary.rally_lengths,
            "rally_length_histogram": summary.rally_length_histogram,
            "shot_counts": summary.shot_counts,
            "stage_timings_ms": summary.stage_timings_ms,
            "final_score": _serialize(summary.final_score),
        }

        with report_path.open("w") as f:
            json.dump(payload, f, indent=2)

        logger.info("Wrote report to %s", report_path)