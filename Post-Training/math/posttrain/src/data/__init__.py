"""Shared dataset builders (SFT, GRPO, future stages)."""

from data.gsm8k import (
    SYSTEM_PROMPT,
    build_gsm8k_grpo_dataset,
    build_gsm8k_sft_dataset,
    extract_gsm8k_answer,
)

__all__ = [
    "SYSTEM_PROMPT",
    "build_gsm8k_grpo_dataset",
    "build_gsm8k_sft_dataset",
    "extract_gsm8k_answer",
]
