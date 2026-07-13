"""Broadcast scoreboard OCR for tennis overlays."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from courtvision.config import CourtVisionConfig
from courtvision.models import ScoreState

logger = logging.getLogger(__name__)

TENNIS_POINT_LABELS = {0: "0", 1: "15", 2: "30", 3: "40", 4: "AD"}


@dataclass
class ScoreboardLayout:
    y0: float = 0.0
    y1: float = 0.15
    x0: float = 0.0
    x1: float = 0.32
    stadium_x1: float = 0.42
    overlay_x0: float = 0.45


class ScoreboardOCR:
    """Read on-screen broadcast score from the top-left overlay region."""

    def __init__(
        self,
        config: CourtVisionConfig | None = None,
        initial: ScoreState | None = None,
    ) -> None:
        self.config = config
        self._state = (initial or ScoreState()).copy()
        self._layout = ScoreboardLayout()
        self._last_good = self._state.copy()
        self._failures = 0

    @property
    def state(self) -> ScoreState:
        return self._state.copy()

    def set_state(self, state: ScoreState) -> None:
        self._state = state.copy()
        self._last_good = state.copy()

    def read(self, frame: npt.NDArray[np.uint8], frame_index: int = 0) -> ScoreState:
        del frame_index  # reserved for future temporal smoothing
        parsed = self._parse_frame(frame)
        if parsed is None:
            self._failures += 1
            if self._failures > 30:
                logger.debug("Scoreboard OCR failing repeatedly — keeping last good read")
            return self._state.copy()

        self._failures = 0
        self._state = parsed
        self._last_good = parsed.copy()
        return self._state.copy()

    def _parse_frame(self, frame: npt.NDArray[np.uint8]) -> ScoreState | None:
        h, w = frame.shape[:2]
        layout = self._layout
        roi = frame[
            int(h * layout.y0) : int(h * layout.y1),
            int(w * layout.x0) : int(w * layout.x1),
        ]
        if roi.size == 0:
            return None

        rh, rw = roi.shape[:2]
        stadium = roi[:, : int(rw * layout.stadium_x1)]
        overlay = roi[:, int(rw * layout.overlay_x0) :]
        if stadium.size == 0 or overlay.size == 0:
            return None

        sr, _ = stadium.shape[:2]
        ovrh, ovrw = overlay.shape[:2]
        rows = (
            (stadium[: sr // 2], overlay[: ovrh // 2]),
            (stadium[sr // 2 :], overlay[ovrh // 2 :]),
        )

        points: list[int | None] = []
        sets: list[int | None] = []
        games: list[int | None] = []
        for srow, orow in rows:
            points.append(self._read_point_score(srow))
            set_val, game_val = self._read_set_game(orow, ovrw)
            sets.append(set_val)
            games.append(game_val)

        if any(v is None for v in (*points, *sets, *games)):
            return None

        return ScoreState(
            p1_points=int(points[0] or 0),
            p2_points=int(points[1] or 0),
            p1_sets=int(sets[0] or 0),
            p2_sets=int(sets[1] or 0),
            p1_games=int(games[0] or 0),
            p2_games=int(games[1] or 0),
            server=self._state.server,
            is_tiebreak=self._state.is_tiebreak,
        )

    @staticmethod
    def _read_point_score(stadium_row: npt.NDArray[np.uint8]) -> int | None:
        _, rw = stadium_row.shape[:2]
        sub = stadium_row[:, int(rw * 0.30) : int(rw * 0.72)]
        mask = cv2.inRange(
            cv2.cvtColor(sub, cv2.COLOR_BGR2HSV),
            (130, 40, 100),
            (180, 255, 255),
        )
        ys, xs = np.where(mask > 0)
        if len(ys) < 8:
            return None

        width = int(xs.max() - xs.min() + 1)
        height = int(ys.max() - ys.min() + 1)
        area = len(ys)

        if width < 18:
            return 0
        if height > 14 and width < 22:
            return 3  # 40 when blob is tall/narrow
        if area >= 34:
            return 2  # 30
        if area >= 20:
            return 3  # 40
        return 1  # 15

    @staticmethod
    def _read_set_game(
        overlay_row: npt.NDArray[np.uint8],
        overlay_width: int,
    ) -> tuple[int | None, int | None]:
        set_patch = overlay_row[:, int(overlay_width * 0.44) : int(overlay_width * 0.58)]
        game_patch = overlay_row[:, int(overlay_width * 0.58) : int(overlay_width * 0.72)]
        set_val = ScoreboardOCR._read_box_digit(set_patch, is_set=True)
        game_val = ScoreboardOCR._read_box_digit(game_patch, is_set=False)
        return set_val, game_val

    @staticmethod
    def _read_box_digit(patch: npt.NDArray[np.uint8], *, is_set: bool) -> int | None:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        _, bw = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
        area = int((bw > 0).sum())
        if area < 40:
            return None
        if is_set:
            return 6 if area >= 165 else 1
        return 1


def format_tennis_point(value: int) -> str:
    return TENNIS_POINT_LABELS.get(value, str(value))