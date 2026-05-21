"""Shared utility helpers for MIT_Forward modules and scripts."""

from __future__ import annotations

import torch


def select_device(requested: str = "auto", use_gpu: bool = False) -> str:
    """Resolve a user device request to ``"cpu"`` or ``"cuda"``."""
    requested = str(requested).lower()
    if use_gpu:
        if not torch.cuda.is_available():
            raise RuntimeError("use_gpu=True but CUDA is not available")
        return requested if requested.startswith("cuda") else "cuda"
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' but CUDA is not available. Use device='cpu' instead.")
    if requested != "cpu" and not requested.startswith("cuda"):
        raise ValueError("device must be 'auto', 'cpu', 'cuda', or a CUDA device string")
    return requested
