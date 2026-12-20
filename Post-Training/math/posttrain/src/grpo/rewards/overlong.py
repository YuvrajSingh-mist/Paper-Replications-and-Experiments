"""DAPO soft overlong length penalty reward."""

from __future__ import annotations

from typing import Any

OVERLONG_MAX_LEN = 512
OVERLONG_BUFFER = 0
OVERLONG_PENALTY_FACTOR = 1.0


def configure_overlong_reward(max_len: int, buffer: int, penalty_factor: float = 1.0) -> None:
    """Configure linear penalty ramp inside ``[max_len - buffer, max_len]``."""
    global OVERLONG_MAX_LEN, OVERLONG_BUFFER, OVERLONG_PENALTY_FACTOR
    OVERLONG_MAX_LEN, OVERLONG_BUFFER, OVERLONG_PENALTY_FACTOR = int(max_len), max(0, int(buffer)), float(penalty_factor)


def score_overlong_length(length: int) -> float:
    """Return ``0.0`` up to threshold, ramping linearly to ``-factor`` at ``max_len``."""
    if OVERLONG_BUFFER <= 0 or OVERLONG_PENALTY_FACTOR == 0.0:
        return 0.0
    threshold = OVERLONG_MAX_LEN - OVERLONG_BUFFER
    if length <= threshold:
        return 0.0
    if length >= OVERLONG_MAX_LEN:
        return -OVERLONG_PENALTY_FACTOR
    return -OVERLONG_PENALTY_FACTOR * (length - threshold) / float(OVERLONG_BUFFER)


def overlong_reward(
    prompts: list[Any],
    completions: list[Any],
    completion_ids: list[list[int]] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Apply DAPO soft overlong penalty using completion token counts."""
    if OVERLONG_BUFFER <= 0 or completion_ids is None:
        return [0.0] * len(completions)
    return [score_overlong_length(len(ids)) for ids in completion_ids]
