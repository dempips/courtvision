"""Device resolution helper: mps → cuda → cpu."""

from __future__ import annotations

import torch


def resolve_device(preferred: str | None = None) -> torch.device:
    """Resolve the best available torch device in priority order."""
    if preferred is not None:
        device = torch.device(preferred)
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return device

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def device_label(device: torch.device) -> str:
    """Return a string label suitable for ultralytics / torch APIs."""
    return str(device)