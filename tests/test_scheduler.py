"""Frame scheduler cadence tests."""

from __future__ import annotations

import numpy as np

from courtvision.config import ScheduleConfig
from courtvision.pipeline.scheduler import FrameScheduler


def _blank_frame() -> np.ndarray:
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_ball_every_frame() -> None:
    sched = FrameScheduler(ScheduleConfig(ball=1, shot_classifier=1))
    for i in range(10):
        tasks = sched.tasks_for_frame(i, _blank_frame())
        assert tasks.shot_classifier
        assert tasks.ball


def test_player_detection_every_third_frame() -> None:
    sched = FrameScheduler(ScheduleConfig(player_detection=3, shot_classifier=1))
    expected = [True, False, False, True, False, False]
    for i, should in enumerate(expected):
        tasks = sched.tasks_for_frame(i, _blank_frame())
        assert tasks.player_detection is should


def test_court_keypoints_every_45_frames() -> None:
    sched = FrameScheduler(ScheduleConfig(court_keypoints=45, shot_classifier=1))
    tasks_0 = sched.tasks_for_frame(0, _blank_frame())
    tasks_44 = sched.tasks_for_frame(44, _blank_frame())
    tasks_45 = sched.tasks_for_frame(45, _blank_frame())
    assert tasks_0.court_keypoints
    assert not tasks_44.court_keypoints
    assert tasks_45.court_keypoints


def test_scoreboard_ocr_every_90_frames() -> None:
    sched = FrameScheduler(ScheduleConfig(scoreboard_ocr=90, shot_classifier=1))
    assert sched.tasks_for_frame(0, _blank_frame()).scoreboard_ocr
    assert not sched.tasks_for_frame(89, _blank_frame()).scoreboard_ocr
    assert sched.tasks_for_frame(90, _blank_frame()).scoreboard_ocr


def test_camera_motion_triggers_court_refresh() -> None:
    sched = FrameScheduler(
        ScheduleConfig(
            court_keypoints=45,
            shot_classifier=1,
            camera_motion_threshold=0.001,
        )
    )
    frame_a = np.zeros((480, 640, 3), dtype=np.uint8)
    frame_b = np.ones((480, 640, 3), dtype=np.uint8) * 255

    sched.tasks_for_frame(1, frame_a)
    tasks = sched.tasks_for_frame(2, frame_b)
    assert tasks.camera_motion_detected
    assert tasks.court_keypoints