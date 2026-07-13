"""Reduce tracked persons to the two active on-court players."""

from __future__ import annotations

from collections import deque

from courtvision.config import CourtVisionConfig
from courtvision.court.homography import CourtHomography
from courtvision.models import Point2D, TrackedPlayer


class PlayerFilter:
    """Pick two moving players with stable labels via spatial zones + anchor matching."""

    def __init__(self, config: CourtVisionConfig) -> None:
        self.config = config
        self._history: dict[int, deque[tuple[float, float]]] = {}
        self._anchor_a: tuple[float, float] | None = None
        self._anchor_b: tuple[float, float] | None = None
        self._locked_tracks: dict[str, int | None] = {"A": None, "B": None}
        self._lock_miss: dict[str, int] = {"A": 0, "B": 0}
        self._lock_miss_limit = 25

    def note_tracks(self, tracks: list[TrackedPlayer]) -> None:
        """Record positions for movement filtering."""
        window = self.config.players.displacement_window
        for track in tracks:
            pos = (track.pixel_position.x, self._camera_y(track))
            if track.track_id not in self._history:
                self._history[track.track_id] = deque(maxlen=window)
            if self._history[track.track_id] and self._history[track.track_id][-1] == pos:
                continue
            self._history[track.track_id].append(pos)

    def filter_players(
        self,
        tracks: list[TrackedPlayer],
        homography: CourtHomography | None,
        frame_height: int | None = None,
        frame_width: int | None = None,
    ) -> list[TrackedPlayer]:
        if not tracks:
            return []

        self.note_tracks(tracks)
        frame_h = frame_height or 720
        frame_w = frame_width or 1280
        min_len = self.config.players.min_track_length

        candidates: list[TrackedPlayer] = []
        for track in tracks:
            if track.track_length < min_len:
                continue
            if not self._is_moving(track):
                continue
            if not self._passes_size_and_edge(track, frame_h, frame_w):
                continue

            court_pos = self._court_position(track, homography)
            track.court_position = court_pos
            if court_pos is not None and homography and homography.matrix is not None:
                margin = self.config.court.playable_margin_m
                if not self._in_playable(
                    court_pos,
                    self.config.court.length_m,
                    self.config.court.width_m,
                    margin,
                ):
                    continue
            elif not self._in_frame_play_area(track, frame_h):
                continue

            candidates.append(track)

        if not candidates:
            return []

        return self._assign_labels(candidates, frame_h)

    def _assign_labels(
        self,
        candidates: list[TrackedPlayer],
        frame_height: int,
    ) -> list[TrackedPlayer]:
        cfg = self.config.players
        min_sep = cfg.min_vertical_separation_px
        ema = cfg.identity_anchor_ema

        near_zone = frame_height * cfg.near_zone_ratio
        far_zone = frame_height * cfg.far_zone_ratio

        near_pool = [c for c in candidates if self._camera_y(c) >= near_zone]
        far_pool = [
            c
            for c in candidates
            if self._camera_y(c) <= far_zone and self._is_moving(c, cfg.far_side_motion_multiplier)
        ]

        player_a = self._pick_for_label("A", near_pool, candidates, prefer_high_y=True)
        player_b = self._pick_for_label("B", far_pool, candidates, prefer_high_y=False)

        if player_a is None and player_b is None:
            return []
        if player_a is None:
            player_b.label = "B"
            self._update_anchor("B", player_b, ema)
            return [player_b]
        if player_b is None:
            player_a.label = "A"
            self._update_anchor("A", player_a, ema)
            return [player_a]

        if player_a.track_id == player_b.track_id:
            player_a.label = "A"
            self._locked_tracks["A"] = player_a.track_id
            self._locked_tracks["B"] = None
            self._update_anchor("A", player_a, ema)
            return [player_a]

        if abs(self._camera_y(player_a) - self._camera_y(player_b)) < min_sep:
            player_a.label = "A"
            self._locked_tracks["A"] = player_a.track_id
            self._update_anchor("A", player_a, ema)
            return [player_a]

        if self._camera_y(player_a) < self._camera_y(player_b):
            player_a, player_b = player_b, player_a

        player_a.label = "A"
        player_b.label = "B"
        self._locked_tracks["A"] = player_a.track_id
        self._locked_tracks["B"] = player_b.track_id
        self._update_anchor("A", player_a, ema)
        self._update_anchor("B", player_b, ema)
        return [player_a, player_b]

    def _pick_for_label(
        self,
        label: str,
        zone_pool: list[TrackedPlayer],
        all_candidates: list[TrackedPlayer],
        *,
        prefer_high_y: bool,
    ) -> TrackedPlayer | None:
        pool = zone_pool if zone_pool else all_candidates
        if not pool:
            return None

        locked_id = self._locked_tracks[label]
        if locked_id is not None:
            for candidate in pool:
                if candidate.track_id == locked_id:
                    self._lock_miss[label] = 0
                    return candidate
            self._lock_miss[label] += 1
            if self._lock_miss[label] < self._lock_miss_limit:
                anchor = self._anchor_a if label == "A" else self._anchor_b
                if anchor is not None:
                    return min(pool, key=lambda c: self._anchor_distance(c, anchor))

        anchor = self._anchor_a if label == "A" else self._anchor_b
        if anchor is not None:
            picked = min(
                pool,
                key=lambda c: self._anchor_distance(c, anchor) - self._movement_score(c) * 2.0,
            )
        elif prefer_high_y:
            picked = max(pool, key=lambda c: (self._camera_y(c), self._movement_score(c)))
        else:
            picked = min(pool, key=lambda c: (self._camera_y(c), -self._movement_score(c)))

        self._locked_tracks[label] = picked.track_id
        self._lock_miss[label] = 0
        return picked

    def _update_anchor(self, label: str, track: TrackedPlayer, ema: float) -> None:
        point = (track.pixel_position.x, self._camera_y(track))
        if label == "A":
            self._anchor_a = self._ema_point(self._anchor_a, point, ema)
        else:
            self._anchor_b = self._ema_point(self._anchor_b, point, ema)

    @staticmethod
    def _ema_point(
        prev: tuple[float, float] | None,
        new: tuple[float, float],
        ema: float,
    ) -> tuple[float, float]:
        if prev is None:
            return new
        return (
            ema * prev[0] + (1.0 - ema) * new[0],
            ema * prev[1] + (1.0 - ema) * new[1],
        )

    @staticmethod
    def _camera_y(track: TrackedPlayer) -> float:
        return track.bbox_xyxy[3]

    @staticmethod
    def _anchor_distance(track: TrackedPlayer, anchor: tuple[float, float]) -> float:
        dx = track.pixel_position.x - anchor[0]
        dy = PlayerFilter._camera_y(track) - anchor[1]
        return float((dx * dx + dy * dy) ** 0.5)

    def _movement_score(self, track: TrackedPlayer) -> float:
        hist = self._history.get(track.track_id)
        if not hist or len(hist) < 2:
            return 0.0
        xs = [p[0] for p in hist]
        ys = [p[1] for p in hist]
        return float(((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2) ** 0.5)

    def _recent_displacement(self, track: TrackedPlayer) -> float:
        hist = self._history.get(track.track_id)
        if not hist or len(hist) < 2:
            return 0.0
        recent = list(hist)[-8:]
        xs = [p[0] for p in recent]
        ys = [p[1] for p in recent]
        return float(((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2) ** 0.5)

    def _is_moving(self, track: TrackedPlayer, multiplier: float = 1.0) -> bool:
        span = self._movement_score(track)
        recent = self._recent_displacement(track)
        bbox_h = max(1.0, track.bbox_xyxy[3] - track.bbox_xyxy[1])
        scale = max(0.35, min(1.0, bbox_h / 180.0))
        min_span = self.config.players.min_displacement_px * scale * multiplier
        min_recent = self.config.players.min_recent_displacement_px * scale * multiplier
        return span >= min_span and recent >= min_recent

    def _passes_size_and_edge(
        self,
        track: TrackedPlayer,
        frame_height: int,
        frame_width: int,
    ) -> bool:
        x1, y1, x2, y2 = track.bbox_xyxy
        bbox_h = y2 - y1
        if bbox_h < self.config.players.min_bbox_height_px:
            return False
        margin = frame_width * self.config.players.edge_margin_ratio
        cx = (x1 + x2) / 2
        if cx < margin or cx > frame_width - margin:
            return False
        if y2 > frame_height * 0.98:
            return False
        return True

    @staticmethod
    def _in_frame_play_area(track: TrackedPlayer, frame_height: int) -> bool:
        x1, y1, x2, y2 = track.bbox_xyxy
        cy = (y1 + y2) / 2
        if cy < frame_height * 0.12 or cy > frame_height * 0.98:
            return False
        area = max(1.0, (x2 - x1) * (y2 - y1))
        return area >= frame_height * frame_height * 0.002

    def _court_position(
        self,
        track: TrackedPlayer,
        homography: CourtHomography | None,
    ) -> Point2D | None:
        if homography is None or homography.matrix is None:
            return None
        return homography.point_to_court(track.pixel_position)

    @staticmethod
    def _in_playable(
        pos: Point2D,
        length: float,
        width: float,
        margin: float,
    ) -> bool:
        return (
            -margin <= pos.x <= length + margin
            and -margin <= pos.y <= width + margin
        )