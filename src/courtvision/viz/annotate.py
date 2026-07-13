"""Supervision-based frame annotation."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt
import supervision as sv

from courtvision.config import CourtVisionConfig
from courtvision.models import BallObservation, FrameResult, TrackedPlayer
from courtvision.viz.minimap import MinimapRenderer
from courtvision.viz.pose_draw import draw_pose_skeleton


class FrameAnnotator:
    """Draw boxes, labels, optional pose/ball overlays, and minimap on output frames."""

    PLAYER_COLORS = {
        "A": (0, 255, 0),
        "B": (0, 140, 255),
    }

    def __init__(self, config: CourtVisionConfig) -> None:
        self.config = config
        self.minimap = MinimapRenderer(config)
        self._box_annotator = sv.BoxAnnotator(thickness=2)
        self._label_annotator = sv.LabelAnnotator(text_scale=0.55, text_padding=4)
        self._trace: list[tuple[int, int]] = []

    def annotate(
        self,
        frame: npt.NDArray[np.uint8],
        result: FrameResult,
    ) -> npt.NDArray[np.uint8]:
        annotated = frame.copy()

        if result.players:
            annotated = self._draw_players(annotated, result.players)

        if result.ball and result.ball.pixel_position:
            annotated = self._draw_ball(annotated, result.ball)

        ball_court = result.ball.court_position if result.ball else None
        mini = self.minimap.render(result.players, ball_court)
        self._overlay_minimap(annotated, mini)
        self._draw_hud(annotated, result)

        if not result.is_active:
            cv2.putText(
                annotated,
                "INACTIVE",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
            )

        return annotated

    def _draw_ball(self, frame: npt.NDArray[np.uint8], ball: BallObservation) -> npt.NDArray[np.uint8]:
        assert ball.pixel_position is not None
        bp = ball.pixel_position
        pt = (int(bp.x), int(bp.y))
        cfg = self.config.video

        if cfg.draw_ball_trail:
            max_gap = cfg.ball_trail_max_gap_px
            if self._trace:
                prev = self._trace[-1]
                if float(np.hypot(pt[0] - prev[0], pt[1] - prev[1])) > max_gap:
                    self._trace.clear()
            self._trace.append(pt)
            while len(self._trace) > cfg.ball_trail_length:
                self._trace.pop(0)

            for i in range(1, len(self._trace)):
                alpha = i / len(self._trace)
                color = (0, int(180 + 75 * alpha), 255)
                cv2.line(frame, self._trace[i - 1], self._trace[i], color, 2)

        cv2.circle(frame, pt, 7, (0, 255, 255), -1)
        cv2.circle(frame, pt, 10, (255, 255, 255), 1)
        return frame

    def _draw_players(
        self,
        frame: npt.NDArray[np.uint8],
        players: list[TrackedPlayer],
    ) -> npt.NDArray[np.uint8]:
        if not players:
            return frame

        if self.config.video.draw_pose_skeleton:
            for player in players:
                if not player.pose_keypoints:
                    continue
                color = self.PLAYER_COLORS.get(player.label or "", (200, 200, 200))
                bbox = player.bbox_xyxy
                draw_pose_skeleton(
                    frame,
                    player.pose_keypoints,
                    color=color,
                    bbox=bbox,
                    min_conf=self.config.video.pose_draw_min_conf,
                )

        xyxy = np.array([list(p.bbox_xyxy) for p in players])
        detections = sv.Detections(
            xyxy=xyxy,
            confidence=np.array([p.confidence for p in players]),
            class_id=np.zeros(len(players), dtype=int),
        )
        labels = [p.label or f"P{p.track_id}" for p in players]

        frame = self._box_annotator.annotate(frame, detections)
        return self._label_annotator.annotate(frame, detections, labels=labels)

    def _draw_hud(self, frame: npt.NDArray[np.uint8], result: FrameResult) -> None:
        if result.ball and result.ball.confidence > 0:
            cv2.putText(
                frame,
                f"ball {result.ball.confidence:.2f}",
                (12, frame.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
            )

    def _overlay_minimap(
        self,
        frame: npt.NDArray[np.uint8],
        minimap: npt.NDArray[np.uint8],
    ) -> None:
        margin = self.config.video.minimap_margin
        h, w = minimap.shape[:2]
        fh, fw = frame.shape[:2]
        x0 = fw - w - margin
        y0 = margin
        frame[y0 : y0 + h, x0 : x0 + w] = minimap
        cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (255, 255, 255), 1)