"""Stub: CV feature -> point-probability adjustment hooks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FeatureAdjustments:
    """Placeholder adjustments derived from CV features."""

    p1_serve_adjustment: float = 0.0
    p2_serve_adjustment: float = 0.0
    rally_momentum_p1: float = 0.0


def compute_adjustments(
    player1_distance_m: float = 0.0,
    player2_distance_m: float = 0.0,
    rally_length: int = 0,
) -> FeatureAdjustments:
    """Stub hook for future live win-probability adjustments from CV metrics."""
    return FeatureAdjustments()