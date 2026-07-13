"""Player identity assignment tests."""

from __future__ import annotations

from collections import deque

from courtvision.config import CourtVisionConfig
from courtvision.models import Point2D, TrackedPlayer
from courtvision.players.player_filter import PlayerFilter


def _track(tid: int, bottom_y: float, x: float = 640.0) -> TrackedPlayer:
    h = 120.0
    w = 60.0
    return TrackedPlayer(
        track_id=tid,
        bbox_xyxy=(x - w / 2, bottom_y - h, x + w / 2, bottom_y),
        confidence=0.9,
        pixel_position=Point2D(x=x, y=bottom_y - h / 2),
        track_length=10,
    )


def _mark_moving(pf: PlayerFilter, *tracks: TrackedPlayer) -> None:
    for track in tracks:
        pf._history[track.track_id] = deque(maxlen=20)
        y = track.bbox_xyxy[3]
        pf._history[track.track_id].append((track.pixel_position.x, y))
        pf._history[track.track_id].append((track.pixel_position.x + 25, y + 10))


def test_labels_stick_to_spatial_zones() -> None:
    pf = PlayerFilter(CourtVisionConfig())
    frame_h = 720
    near = _track(1, bottom_y=650.0, x=500.0)
    far = _track(2, bottom_y=180.0, x=640.0)
    _mark_moving(pf, near, far)

    players = pf.filter_players([near, far], homography=None, frame_height=frame_h)
    assert len(players) == 2
    by_label = {p.label: p for p in players}
    assert by_label["A"].track_id == 1
    assert by_label["B"].track_id == 2


def test_swapped_track_ids_keep_spatial_labels() -> None:
    pf = PlayerFilter(CourtVisionConfig())
    frame_h = 720
    near = _track(99, bottom_y=640.0, x=520.0)
    far = _track(88, bottom_y=200.0, x=620.0)
    _mark_moving(pf, near, far)

    players = pf.filter_players([near, far], homography=None, frame_height=frame_h)
    assert {p.label for p in players} == {"A", "B"}
    assert next(p for p in players if p.label == "A").bbox_xyxy[3] > 600
    assert next(p for p in players if p.label == "B").bbox_xyxy[3] < 250