"""Top-down court minimap renderer."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from courtvision.config import CourtVisionConfig
from courtvision.models import Point2D, TrackedPlayer


class MinimapRenderer:
    """Render a top-down court view with player and ball positions."""

    def __init__(self, config: CourtVisionConfig) -> None:
        self.config = config
        w, h = config.video.minimap_size
        self.width = w
        self.height = h
        self._court_len = config.court.length_m
        self._court_wid = config.court.width_m

    def render(
        self,
        players: list[TrackedPlayer],
        ball_court: Point2D | None = None,
    ) -> npt.NDArray[np.uint8]:
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        canvas[:] = (34, 80, 34)

        self._draw_court_lines(canvas)

        for player in players:
            if player.court_position is None:
                continue
            px, py = self._to_minimap(player.court_position)
            cv2.circle(canvas, (px, py), 6, (0, 165, 255), -1)
            cv2.putText(
                canvas,
                str(player.track_id),
                (px + 8, py),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )

        if ball_court is not None:
            bx, by = self._to_minimap(ball_court)
            cv2.circle(canvas, (bx, by), 4, (0, 255, 255), -1)

        return canvas

    def _to_minimap(self, pos: Point2D) -> tuple[int, int]:
        x = int(pos.x / self._court_len * (self.width - 10)) + 5
        y = int(pos.y / self._court_wid * (self.height - 10)) + 5
        return x, y

    def _draw_court_lines(self, canvas: npt.NDArray[np.uint8]) -> None:
        margin = 5
        cv2.rectangle(
            canvas,
            (margin, margin),
            (self.width - margin, self.height - margin),
            (255, 255, 255),
            1,
        )
        mid_x = self.width // 2
        cv2.line(canvas, (mid_x, margin), (mid_x, self.height - margin), (255, 255, 255), 1)
        mid_y = self.height // 2
        cv2.line(canvas, (margin, mid_y), (self.width - margin, mid_y), (255, 255, 255), 1)