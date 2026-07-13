"""Ball trajectory smoothing, gap interpolation, and bounce detection.

Note on speed estimation
------------------------
Single-camera broadcast footage lacks reliable depth (z-axis). Speed estimates
derived from pixel or court-plane motion are only trustworthy for segments where
the ball travels approximately in the court plane — notably serve contact through
first bounce. Post-bounce flight and lobs carry significant projection error.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import savgol_filter

from courtvision.config import BallConfig
from courtvision.court.homography import CourtHomography
from courtvision.models import BallObservation, BounceEvent, Point2D


@dataclass
class TrajectoryState:
    """Maintains ball trajectory history."""

    raw_observations: list[BallObservation] = field(default_factory=list)
    observations: list[BallObservation] = field(default_factory=list)
    smoothed_pixel: list[Point2D | None] = field(default_factory=list)
    smoothed_court: list[Point2D | None] = field(default_factory=list)
    bounces: list[BounceEvent] = field(default_factory=list)


class BallTrajectory:
    """Smoothing, interpolation, and bounce detection for ball observations."""

    # Rolling window: processing the full history every frame is O(n^2) over
    # the video; a few seconds of context is plenty for smoothing and bounces.
    WINDOW_OBSERVATIONS = 120

    def __init__(self, config: BallConfig) -> None:
        self.config = config
        self.state = TrajectoryState()

    def add_observation(
        self,
        obs: BallObservation,
        homography: CourtHomography | None = None,
    ) -> BallObservation:
        court_pos = obs.court_position
        if court_pos is None and homography is not None and obs.pixel_position is not None:
            court_pos = homography.point_to_court(obs.pixel_position)

        enriched = BallObservation(
            frame_index=obs.frame_index,
            pixel_position=obs.pixel_position,
            court_position=court_pos,
            confidence=obs.confidence,
        )
        self.state.raw_observations.append(enriched)
        if len(self.state.raw_observations) > self.WINDOW_OBSERVATIONS:
            del self.state.raw_observations[: -self.WINDOW_OBSERVATIONS]
        self.state.observations = list(self.state.raw_observations)
        self._interpolate_gaps()
        self._smooth()
        self._detect_bounces()
        return enriched

    def _interpolate_gaps(self) -> None:
        obs = self.state.observations
        if len(obs) < 2:
            return

        max_gap = self.config.max_gap_frames
        filled: list[BallObservation] = []

        for i in range(len(obs)):
            filled.append(obs[i])
            if i >= len(obs) - 1:
                continue

            gap = obs[i + 1].frame_index - obs[i].frame_index - 1
            if gap <= 0 or gap > max_gap:
                continue
            if not (obs[i].pixel_position and obs[i + 1].pixel_position):
                continue

            px0 = obs[i].pixel_position
            px1 = obs[i + 1].pixel_position
            assert px0 is not None and px1 is not None

            for g in range(1, gap + 1):
                t = g / (gap + 1)
                interp_px = Point2D(
                    x=px0.x + t * (px1.x - px0.x),
                    y=px0.y + t * (px1.y - px0.y),
                )
                interp_court = None
                if obs[i].court_position and obs[i + 1].court_position:
                    c0 = obs[i].court_position
                    c1 = obs[i + 1].court_position
                    interp_court = Point2D(
                        x=c0.x + t * (c1.x - c0.x),
                        y=c0.y + t * (c1.y - c0.y),
                    )
                filled.append(
                    BallObservation(
                        frame_index=obs[i].frame_index + g,
                        pixel_position=interp_px,
                        court_position=interp_court,
                        confidence=min(obs[i].confidence, obs[i + 1].confidence) * 0.5,
                    )
                )

        self.state.observations = filled

    def _smooth(self) -> None:
        obs = self.state.observations
        window = self.config.smoothing_window
        poly = self.config.smoothing_polyorder

        if len(obs) < window:
            self.state.smoothed_pixel = [o.pixel_position for o in obs]
            self.state.smoothed_court = [o.court_position for o in obs]
            return

        ys = np.array([o.pixel_position.y if o.pixel_position else np.nan for o in obs])
        xs = np.array([o.pixel_position.x if o.pixel_position else np.nan for o in obs])

        ys_smooth = self._savgol_nan(ys, window, poly)
        xs_smooth = self._savgol_nan(xs, window, poly)

        self.state.smoothed_pixel = [
            Point2D(x=float(xs_smooth[i]), y=float(ys_smooth[i]))
            if not np.isnan(xs_smooth[i])
            else None
            for i in range(len(obs))
        ]

        cy = np.array([o.court_position.y if o.court_position else np.nan for o in obs])
        cx = np.array([o.court_position.x if o.court_position else np.nan for o in obs])
        if not np.all(np.isnan(cy)):
            cy_s = self._savgol_nan(cy, window, poly)
            cx_s = self._savgol_nan(cx, window, poly)
            self.state.smoothed_court = [
                Point2D(x=float(cx_s[i]), y=float(cy_s[i]))
                if not np.isnan(cx_s[i])
                else None
                for i in range(len(obs))
            ]
        else:
            self.state.smoothed_court = [None] * len(obs)

    def _savgol_nan(self, arr: np.ndarray, window: int, poly: int) -> np.ndarray:
        valid = ~np.isnan(arr)
        count = int(valid.sum())
        if count < poly + 2:
            return arr.copy()
        effective_window = window if count >= window else (count if count % 2 == 1 else count - 1)
        if effective_window < poly + 2:
            return arr.copy()
        out = arr.copy()
        out[valid] = savgol_filter(arr[valid], window_length=effective_window, polyorder=poly)
        return out

    def _detect_bounces(self) -> None:
        """Detect bounces as local minima in vertical trajectory + direction change."""
        obs = self.state.observations
        if len(obs) < 5:
            return

        self.state.bounces.clear()
        ys = np.array([o.pixel_position.y if o.pixel_position else np.nan for o in obs])

        for i in range(2, len(ys) - 2):
            if np.isnan(ys[i]) or np.isnan(ys[i - 1]) or np.isnan(ys[i + 1]):
                continue
            if ys[i] <= ys[i - 1] and ys[i] <= ys[i + 1]:
                if ys[i] <= ys[i - 2] and ys[i] <= ys[i + 2]:
                    dy_before = ys[i] - ys[i - 1]
                    dy_after = ys[i + 1] - ys[i]
                    if dy_before <= 0 and dy_after >= 0 and (dy_before < 0 or dy_after > 0):
                        px = obs[i].pixel_position
                        if px is None:
                            continue
                        court = obs[i].court_position
                        self.state.bounces.append(
                            BounceEvent(
                                frame_index=obs[i].frame_index,
                                pixel_position=px,
                                court_position=court,
                            )
                        )

    def latest_bounces(self) -> list[BounceEvent]:
        return list(self.state.bounces)