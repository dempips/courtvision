"""Supervision ByteTrack wrapper for identity persistence."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import supervision as sv

from courtvision.config import CourtVisionConfig
from courtvision.models import Point2D, TrackedPlayer
from courtvision.players.detector import PersonDetector


class PlayerTracker:
    """ByteTrack-based multi-person tracker."""

    def __init__(self, config: CourtVisionConfig, detector: PersonDetector) -> None:
        self.config = config
        self.detector = detector
        self._tracker = sv.ByteTrack(
            track_activation_threshold=config.models.person_detector.confidence,
            lost_track_buffer=30,
            minimum_matching_threshold=0.8,
            frame_rate=30,
        )
        self._track_lengths: dict[int, int] = {}
        self._last_tracks: list[TrackedPlayer] = []

    def update(
        self,
        frame: npt.NDArray[np.uint8],
        run_detection: bool,
    ) -> list[TrackedPlayer]:
        if run_detection:
            detections = self.detector.detect_sv(frame)
            tracked = self._tracker.update_with_detections(detections)
            self._last_tracks = self._to_players(tracked)
        else:
            tracked = self._tracker.update_with_detections(sv.Detections.empty())
            if len(tracked) > 0:
                self._last_tracks = self._to_players(tracked)

        return self._last_tracks

    def _to_players(self, tracked: sv.Detections) -> list[TrackedPlayer]:
        players: list[TrackedPlayer] = []
        if tracked.tracker_id is None:
            return players

        for i in range(len(tracked)):
            tid = int(tracked.tracker_id[i])
            xyxy = tracked.xyxy[i]
            conf = float(tracked.confidence[i]) if tracked.confidence is not None else 0.0
            cx = (xyxy[0] + xyxy[2]) / 2
            cy = (xyxy[1] + xyxy[3]) / 2
            self._track_lengths[tid] = self._track_lengths.get(tid, 0) + 1
            players.append(
                TrackedPlayer(
                    track_id=tid,
                    bbox_xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                    confidence=conf,
                    pixel_position=Point2D(x=float(cx), y=float(cy)),
                    track_length=self._track_lengths[tid],
                )
            )
        return players