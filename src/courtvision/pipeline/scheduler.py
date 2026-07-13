"""Per-model frame cadence scheduler."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import numpy.typing as npt

from courtvision.config import ScheduleConfig


@dataclass
class ScheduledTasks:
    """Which models should run on the current frame."""

    shot_classifier: bool = False
    ball: bool = False
    player_detection: bool = False
    court_keypoints: bool = False
    scoreboard_ocr: bool = False
    camera_motion_detected: bool = False


@dataclass
class FrameScheduler:
    """Config-driven frame scheduling with camera motion detection."""

    config: ScheduleConfig
    _prev_gray: npt.NDArray[np.float32] | None = field(default=None, repr=False)
    _last_court_frame: int = field(default=-1, repr=False)

    def should_run(self, model: str, frame_index: int, force: bool = False) -> bool:
        interval = getattr(self.config, model, 1)
        if interval <= 0:
            return False
        return force or (frame_index % interval == 0)

    def detect_camera_motion(self, frame: npt.NDArray[np.uint8]) -> bool:
        """Cheap global motion check via downscaled frame differencing."""
        scale = self.config.camera_motion_downscale
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (int(w * scale), int(h * scale)))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        if self._prev_gray is None:
            self._prev_gray = gray
            return False

        diff = np.mean(np.abs(gray - self._prev_gray))
        self._prev_gray = gray
        return diff >= self.config.camera_motion_threshold

    def tasks_for_frame(
        self,
        frame_index: int,
        frame: npt.NDArray[np.uint8],
    ) -> ScheduledTasks:
        """Determine which models fire on this frame."""
        tasks = ScheduledTasks()

        tasks.shot_classifier = self.should_run("shot_classifier", frame_index)
        if not tasks.shot_classifier:
            return tasks

        tasks.ball = self.should_run("ball", frame_index)
        tasks.player_detection = self.should_run("player_detection", frame_index)
        tasks.scoreboard_ocr = self.should_run("scoreboard_ocr", frame_index)

        motion = self.detect_camera_motion(frame)
        tasks.camera_motion_detected = motion

        periodic_court = self.should_run("court_keypoints", frame_index)
        force_court = motion and frame_index != self._last_court_frame
        tasks.court_keypoints = periodic_court or force_court
        if tasks.court_keypoints:
            self._last_court_frame = frame_index

        return tasks