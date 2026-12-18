"""Torch dtype helpers for train (SFT / GRPO)."""

from __future__ import annotations

import torch


def pick_torch_dtype(*, bf16: bool = False) -> torch.dtype:
    """Weights dtype for CausalLM load.

    ``bf16=True`` only forces bfloat16 on CUDA today; MPS still loads float32
    (Trainer ``bf16:`` / autocast is separate).
    """
    if bf16 and torch.cuda.is_available():
        return torch.bfloat16
    if torch.backends.mps.is_available() or torch.cuda.is_available():
        return torch.float32
    return torch.float32
