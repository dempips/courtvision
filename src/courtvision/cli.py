"""CourtVision CLI."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from courtvision.config import load_config
from courtvision.models import ScoreState
from courtvision.odds.markov import compute_match_odds, parse_score_string
from courtvision.pipeline.analyzer import MatchAnalyzer

app = typer.Typer(name="courtvision", help="Offline tennis match analysis pipeline")
console = Console()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
    )


@app.command()
def analyze(
    video: Path = typer.Argument(..., help="Path to input match video (mp4)"),
    output: Path = typer.Option(Path("out"), "--output", "-o", help="Output directory"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Config YAML path"),
    max_frames: Optional[int] = typer.Option(None, "--max-frames", help="Limit frames processed"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    p1_serve: Optional[float] = typer.Option(None, help="Override P1 serve win prob for odds stub"),
    p2_serve: Optional[float] = typer.Option(None, help="Override P2 serve win prob for odds stub"),
) -> None:
    """Analyze a recorded tennis match video."""
    _setup_logging(verbose)

    cfg = load_config(config)
    if max_frames is not None:
        cfg.analyzer.max_frames = max_frames

    if not video.exists():
        console.print(f"[red]Video not found:[/red] {video}")
        raise typer.Exit(code=1)

    console.print(f"[bold]Analyzing[/bold] {video}")
    console.print(f"Output directory: {output}")

    analyzer = MatchAnalyzer(cfg)
    summary = analyzer.analyze(video, output)

    table = Table(title="Match Analysis Summary")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Total frames", str(summary.total_frames))
    table.add_row("Active frames", str(summary.active_frames))
    table.add_row("Rallies detected", str(len(summary.rally_lengths)))

    for pid, metrics in summary.player_metrics.items():
        table.add_row(f"Player {pid} distance (m)", f"{metrics.total_distance_m:.1f}")
        table.add_row(f"Player {pid} avg speed (m/s)", f"{metrics.avg_speed_mps:.2f}")
        table.add_row(f"Player {pid} top speed (m/s)", f"{metrics.top_speed_mps:.2f}")

    table.add_row("Shots detected", str(summary.shot_counts))

    console.print(table)

    if summary.stage_timings_ms:
        timing_table = Table(title="Stage Timings (ms)")
        timing_table.add_column("Stage")
        timing_table.add_column("Total ms")
        for stage, ms in sorted(summary.stage_timings_ms.items()):
            timing_table.add_row(stage, f"{ms:.1f}")
        console.print(timing_table)

    p1_sw = p1_serve or cfg.odds.p1_serve_win
    p2_sw = p2_serve or cfg.odds.p2_serve_win
    odds = compute_match_odds(p1_sw, p2_sw, cfg.odds.best_of, summary.final_score)
    console.print(
        f"\n[bold]Win probability stub[/bold] — P1: {odds.p1_win_prob:.1%} "
        f"({odds.p1_decimal_odds:.2f}) | P2: {odds.p2_win_prob:.1%} ({odds.p2_decimal_odds:.2f})"
    )


@app.command()
def odds(
    p1_serve: float = typer.Option(..., "--p1-serve", help="P1 point-win-on-serve probability"),
    p2_serve: float = typer.Option(..., "--p2-serve", help="P2 point-win-on-serve probability"),
    best_of: int = typer.Option(3, "--best-of", help="Best-of sets (3 or 5)"),
    score: Optional[str] = typer.Option(
        None,
        "--score",
        help="Score string: sets,games,points,server e.g. '0-0,0-0,0-0,s1'",
    ),
) -> None:
    """Compute match win probabilities from serve statistics."""
    score_state = parse_score_string(score) if score else ScoreState()
    result = compute_match_odds(p1_serve, p2_serve, best_of, score_state)

    table = Table(title=f"Match Odds (best of {best_of})")
    table.add_column("Player")
    table.add_column("Win Prob")
    table.add_column("Decimal Odds")
    table.add_row("Player 1", f"{result.p1_win_prob:.4f}", f"{result.p1_decimal_odds:.2f}")
    table.add_row("Player 2", f"{result.p2_win_prob:.4f}", f"{result.p2_decimal_odds:.2f}")
    console.print(table)


if __name__ == "__main__":
    app()