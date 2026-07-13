"""Central runtime bootstrap for CourtVision."""

from __future__ import annotations

import os


def bootstrap_runtime() -> None:
    """Set environment variables required for local inference."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")