"""Scoreboard OCR tests."""

from __future__ import annotations

import cv2

from courtvision.score.ocr import ScoreboardOCR, format_tennis_point


def test_read_sample_clip_scoreboard() -> None:
    cap = cv2.VideoCapture("data/samples/clip30s.mp4")
    for _ in range(5):
        cap.read()
    ok, frame = cap.read()
    cap.release()
    assert ok

    ocr = ScoreboardOCR()
    score = ocr.read(frame, 5)
    assert score.p1_sets == 6
    assert score.p2_sets == 1
    assert score.p1_games == 1
    assert score.p2_games == 1
    assert score.p1_points in (2, 3)
    assert score.p2_points in (2, 3)


def test_format_tennis_point() -> None:
    assert format_tennis_point(2) == "30"
    assert format_tennis_point(3) == "40"