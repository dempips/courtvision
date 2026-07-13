"""Markov match model analytic sanity checks."""

from __future__ import annotations

import pytest

from courtvision.models import ScoreState
from courtvision.odds.markov import MarkovMatchModel, compute_match_odds


def test_symmetric_serve_equal_match_prob() -> None:
    model = MarkovMatchModel(0.5, 0.5, best_of=3)
    prob = model.match_win_prob(ScoreState())
    assert prob == pytest.approx(0.5, abs=0.01)


def test_server_advantage_monotonicity() -> None:
    low = compute_match_odds(0.55, 0.55, best_of=3)
    high = compute_match_odds(0.70, 0.55, best_of=3)
    assert high.p1_win_prob > low.p1_win_prob


def test_higher_serve_prob_higher_match_prob() -> None:
    baseline = compute_match_odds(0.60, 0.60, best_of=3)
    improved = compute_match_odds(0.65, 0.60, best_of=3)
    assert improved.p1_win_prob > baseline.p1_win_prob


def test_decimal_odds_reciprocal() -> None:
    result = compute_match_odds(0.65, 0.60, best_of=3)
    assert result.p1_decimal_odds == pytest.approx(1.0 / result.p1_win_prob, rel=1e-3)
    assert result.p2_decimal_odds == pytest.approx(1.0 / result.p2_win_prob, rel=1e-3)


def test_score_state_changes_probability() -> None:
    level = compute_match_odds(0.65, 0.60, best_of=3, score=ScoreState())
    ahead = compute_match_odds(
        0.65,
        0.60,
        best_of=3,
        score=ScoreState(p1_sets=1, p2_sets=0),
    )
    assert ahead.p1_win_prob > level.p1_win_prob