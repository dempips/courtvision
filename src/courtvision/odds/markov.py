"""Barnett–Clarke style Markov chain tennis match win probability.

Pure Python module with no CV dependencies. Computes match win probability
from per-player point-on-serve win rates via full recursive state exploration.
"""

from __future__ import annotations

from dataclasses import dataclass

from courtvision.models import ScoreState


@dataclass(frozen=True)
class MatchOdds:
    """Match win probabilities and decimal odds."""

    p1_win_prob: float
    p2_win_prob: float
    p1_decimal_odds: float
    p2_decimal_odds: float
    best_of: int


def _is_tiebreak_won(tb_p1: int, tb_p2: int) -> int | None:
    if tb_p1 >= 7 and tb_p1 - tb_p2 >= 2:
        return 1
    if tb_p2 >= 7 and tb_p2 - tb_p1 >= 2:
        return 2
    return None


def _is_set_won(p1_games: int, p2_games: int) -> int | None:
    if p1_games >= 6 and p1_games - p2_games >= 2:
        return 1
    if p2_games >= 6 and p2_games - p1_games >= 2:
        return 2
    return None


def _is_match_won(p1_sets: int, p2_sets: int, sets_to_win: int) -> int | None:
    if p1_sets >= sets_to_win:
        return 1
    if p2_sets >= sets_to_win:
        return 2
    return None


def _next_server(current: int) -> int:
    return 2 if current == 1 else 1


def _tiebreak_server(server: int, total_points: int) -> int:
    if total_points == 0:
        return server
    cycle = (total_points + 1) // 2
    if cycle % 2 == 0:
        return server
    return _next_server(server)


def _compact_tiebreak_points(p1_pts: int, p2_pts: int) -> tuple[int, int]:
    if _is_tiebreak_won(p1_pts, p2_pts) is not None:
        return p1_pts, p2_pts
    if p1_pts >= 6 and p2_pts >= 6:
        diff = p1_pts - p2_pts
        if diff == 0:
            return 6, 6
        if diff == 1:
            return 7, 6
        if diff == -1:
            return 6, 7
    return p1_pts, p2_pts


class MarkovMatchModel:
    """Recursive Markov model for tennis match outcomes."""

    def __init__(
        self,
        p1_serve_win: float,
        p2_serve_win: float,
        best_of: int = 3,
    ) -> None:
        if not 0.0 < p1_serve_win < 1.0:
            raise ValueError("p1_serve_win must be in (0, 1)")
        if not 0.0 < p2_serve_win < 1.0:
            raise ValueError("p2_serve_win must be in (0, 1)")
        if best_of not in (3, 5):
            raise ValueError("best_of must be 3 or 5")

        self.p1_serve_win = p1_serve_win
        self.p2_serve_win = p2_serve_win
        self.sets_to_win = (best_of + 1) // 2
        self.best_of = best_of
        self._cache: dict[tuple, float] = {}
        self._game_cache: dict[tuple, float] = {}
        self._tb_cache: dict[tuple, float] = {}
        self._tb_deuce_probs = self._compute_tiebreak_deuce_probs()

    def match_win_prob(self, score: ScoreState | None = None) -> float:
        s = score or ScoreState()
        if s.is_tiebreak:
            return self._recurse_tiebreak(
                s.p1_points,
                s.p2_points,
                s.p1_games,
                s.p2_games,
                s.p1_sets,
                s.p2_sets,
                s.server,
            )
        return self._recurse_game(
            s.p1_points,
            s.p2_points,
            s.p1_games,
            s.p2_games,
            s.p1_sets,
            s.p2_sets,
            s.server,
        )

    def _p1_point_prob(self, server: int) -> float:
        return self.p1_serve_win if server == 1 else (1.0 - self.p2_serve_win)

    def _compute_tiebreak_deuce_probs(self) -> dict[tuple[str, int], float]:
        """Iteratively solve tiebreak deuce/mini-advantage states for each server."""
        probs: dict[tuple[str, int], float] = {("D", 1): 0.5, ("D", 2): 0.5, ("W", 1): 0.5, ("W", 2): 0.5, ("L", 1): 0.5, ("L", 2): 0.5}

        for _ in range(40):
            for server in (1, 2):
                q = self._p1_point_prob(server)
                ns12 = _tiebreak_server(server, 12)
                ns13 = _tiebreak_server(server, 13)

                probs[("W", server)] = q + (1 - q) * probs[("D", ns13)]
                probs[("L", server)] = q * probs[("D", ns13)]
                probs[("D", server)] = q * probs[("W", ns12)] + (1 - q) * probs[("L", ns12)]

        return probs

    def _p1_wins_game_prob(self, p1_pts: int, p2_pts: int, server: int) -> float:
        key = (p1_pts, p2_pts, server)
        if key in self._game_cache:
            return self._game_cache[key]

        if p1_pts >= 4 and p1_pts - p2_pts >= 2:
            self._game_cache[key] = 1.0
            return 1.0
        if p2_pts >= 4 and p2_pts - p1_pts >= 2:
            self._game_cache[key] = 0.0
            return 0.0

        q = self._p1_point_prob(server)

        if p1_pts >= 3 and p2_pts >= 3:
            if p1_pts == p2_pts:
                deuce = (q * q) / (q * q + (1 - q) * (1 - q))
                self._game_cache[key] = deuce
                return deuce
            if p1_pts - p2_pts == 1:
                adv = q + (1 - q) * self._p1_wins_game_prob(3, 3, server)
                self._game_cache[key] = adv
                return adv
            if p2_pts - p1_pts == 1:
                adv = q * self._p1_wins_game_prob(3, 3, server)
                self._game_cache[key] = adv
                return adv

        win = self._p1_wins_game_prob(p1_pts + 1, p2_pts, server)
        lose = self._p1_wins_game_prob(p1_pts, p2_pts + 1, server)
        prob = q * win + (1 - q) * lose
        self._game_cache[key] = prob
        return prob

    def _p1_wins_tiebreak_prob(self, p1_pts: int, p2_pts: int, server: int) -> float:
        p1_pts, p2_pts = _compact_tiebreak_points(p1_pts, p2_pts)
        key = (p1_pts, p2_pts, server)
        if key in self._tb_cache:
            return self._tb_cache[key]

        winner = _is_tiebreak_won(p1_pts, p2_pts)
        if winner == 1:
            self._tb_cache[key] = 1.0
            return 1.0
        if winner == 2:
            self._tb_cache[key] = 0.0
            return 0.0

        if p1_pts == 6 and p2_pts == 6:
            prob = self._tb_deuce_probs[("D", server)]
            self._tb_cache[key] = prob
            return prob
        if p1_pts == 7 and p2_pts == 6:
            prob = self._tb_deuce_probs[("W", server)]
            self._tb_cache[key] = prob
            return prob
        if p1_pts == 6 and p2_pts == 7:
            prob = self._tb_deuce_probs[("L", server)]
            self._tb_cache[key] = prob
            return prob

        total = p1_pts + p2_pts
        next_server = _tiebreak_server(server, total)
        q = self._p1_point_prob(server)

        win = self._p1_wins_tiebreak_prob(p1_pts + 1, p2_pts, next_server)
        lose = self._p1_wins_tiebreak_prob(p1_pts, p2_pts + 1, next_server)
        prob = q * win + (1 - q) * lose
        self._tb_cache[key] = prob
        return prob

    def _recurse_game(
        self,
        p1_pts: int,
        p2_pts: int,
        p1_games: int,
        p2_games: int,
        p1_sets: int,
        p2_sets: int,
        server: int,
    ) -> float:
        key = ("g", p1_pts, p2_pts, p1_games, p2_games, p1_sets, p2_sets, server)
        if key in self._cache:
            return self._cache[key]

        match_winner = _is_match_won(p1_sets, p2_sets, self.sets_to_win)
        if match_winner == 1:
            self._cache[key] = 1.0
            return 1.0
        if match_winner == 2:
            self._cache[key] = 0.0
            return 0.0

        p1_wins_game = self._p1_wins_game_prob(p1_pts, p2_pts, server)
        next_server = _next_server(server)

        if p1_games == 6 and p2_games == 6:
            result = self._recurse_tiebreak(0, 0, 6, 6, p1_sets, p2_sets, server)
            self._cache[key] = result
            return result

        result_p1 = self._after_game(p1_games + 1, p2_games, p1_sets, p2_sets, next_server)
        result_p2 = self._after_game(p1_games, p2_games + 1, p1_sets, p2_sets, next_server)
        result = p1_wins_game * result_p1 + (1 - p1_wins_game) * result_p2
        self._cache[key] = result
        return result

    def _after_game(
        self,
        p1_games: int,
        p2_games: int,
        p1_sets: int,
        p2_sets: int,
        server: int,
    ) -> float:
        if p1_games == 6 and p2_games == 6:
            return self._recurse_tiebreak(0, 0, 6, 6, p1_sets, p2_sets, server)

        set_winner = _is_set_won(p1_games, p2_games)
        if set_winner == 1:
            return self._recurse_game(0, 0, 0, 0, p1_sets + 1, p2_sets, server)
        if set_winner == 2:
            return self._recurse_game(0, 0, 0, 0, p1_sets, p2_sets + 1, server)
        return self._recurse_game(0, 0, p1_games, p2_games, p1_sets, p2_sets, server)

    def _recurse_tiebreak(
        self,
        p1_pts: int,
        p2_pts: int,
        p1_games: int,
        p2_games: int,
        p1_sets: int,
        p2_sets: int,
        server: int,
    ) -> float:
        key = ("tb", p1_pts, p2_pts, p1_games, p2_games, p1_sets, p2_sets, server)
        if key in self._cache:
            return self._cache[key]

        match_winner = _is_match_won(p1_sets, p2_sets, self.sets_to_win)
        if match_winner == 1:
            self._cache[key] = 1.0
            return 1.0
        if match_winner == 2:
            self._cache[key] = 0.0
            return 0.0

        p1_wins_tb = self._p1_wins_tiebreak_prob(p1_pts, p2_pts, server)
        next_server = _next_server(server)
        win_set = self._recurse_game(0, 0, 0, 0, p1_sets + 1, p2_sets, next_server)
        lose_set = self._recurse_game(0, 0, 0, 0, p1_sets, p2_sets + 1, next_server)
        result = p1_wins_tb * win_set + (1 - p1_wins_tb) * lose_set
        self._cache[key] = result
        return result


def compute_match_odds(
    p1_serve_win: float,
    p2_serve_win: float,
    best_of: int = 3,
    score: ScoreState | None = None,
) -> MatchOdds:
    model = MarkovMatchModel(p1_serve_win, p2_serve_win, best_of)
    p1_prob = model.match_win_prob(score)
    p2_prob = 1.0 - p1_prob
    return MatchOdds(
        p1_win_prob=p1_prob,
        p2_win_prob=p2_prob,
        p1_decimal_odds=1.0 / p1_prob if p1_prob > 0 else float("inf"),
        p2_decimal_odds=1.0 / p2_prob if p2_prob > 0 else float("inf"),
        best_of=best_of,
    )


def parse_score_string(score: str) -> ScoreState:
    parts = [p.strip() for p in score.split(",")]
    state = ScoreState()
    if len(parts) >= 1 and "-" in parts[0]:
        a, b = parts[0].split("-")
        state.p1_sets, state.p2_sets = int(a), int(b)
    if len(parts) >= 2 and "-" in parts[1]:
        a, b = parts[1].split("-")
        state.p1_games, state.p2_games = int(a), int(b)
    if len(parts) >= 3 and "-" in parts[2]:
        a, b = parts[2].split("-")
        state.p1_points, state.p2_points = int(a), int(b)
    if len(parts) >= 4:
        srv = parts[3].lower().replace("s", "")
        state.server = int(srv) if srv in ("1", "2") else 1
    if len(parts) >= 5 and parts[4].lower() in ("tb", "tiebreak", "1", "true"):
        state.is_tiebreak = True
    return state