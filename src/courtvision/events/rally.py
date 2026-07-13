"""Rally segmentation and rally length statistics."""

from __future__ import annotations

from dataclasses import dataclass, field

from courtvision.models import RallyStats, ShotEvent


@dataclass
class RallySegmenter:
    """Segment rallies from shot events and ball activity."""

    gap_frames: int = 90
    _current_start: int | None = field(default=None, repr=False)
    _last_activity: int = field(default=-1, repr=False)
    _shot_count: int = field(default=0, repr=False)
    rallies: list[RallyStats] = field(default_factory=list)

    def update(self, frame_index: int, shots: list[ShotEvent], ball_visible: bool) -> RallyStats | None:
        completed: RallyStats | None = None

        if shots or ball_visible:
            if self._current_start is None:
                self._current_start = frame_index
                self._shot_count = 0
            self._last_activity = frame_index
            self._shot_count += len(shots)

        if self._current_start is not None and self._last_activity >= 0:
            if frame_index - self._last_activity > self.gap_frames:
                completed = RallyStats(
                    start_frame=self._current_start,
                    end_frame=self._last_activity,
                    shot_count=self._shot_count,
                    length_frames=self._last_activity - self._current_start,
                )
                self.rallies.append(completed)
                self._current_start = None
                self._shot_count = 0

        return completed

    def finalize(self) -> RallyStats | None:
        if self._current_start is None or self._last_activity < 0:
            return None
        rally = RallyStats(
            start_frame=self._current_start,
            end_frame=self._last_activity,
            shot_count=self._shot_count,
            length_frames=self._last_activity - self._current_start,
        )
        self.rallies.append(rally)
        self._current_start = None
        return rally

    def length_histogram(self) -> dict[int, int]:
        hist: dict[int, int] = {}
        for r in self.rallies:
            bucket = max(1, r.shot_count)
            hist[bucket] = hist.get(bucket, 0) + 1
        return hist