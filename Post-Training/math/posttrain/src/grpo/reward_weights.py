"""Parse nested ``grpo.reward_weights`` → TRL list + optional format partial weights."""

from __future__ import annotations

from typing import Any


def _first_float(value: Any, *, name: str) -> float:
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"reward_weights.{name} list is empty")
        return float(value[0])
    return float(value)


def resolve_reward_weights(raw: Any) -> tuple[list[float] | None, tuple[float, float, float] | None]:
    """Return ``([w_answer, w_format], (reasoning, numeric_answer, empty_tags) | None)``.

    Nested YAML (preferred)::

        reward_weights:
          answer: [2.0]
          format: [1.0, 0.4, 0.5, 0.1]  # TRL weight + partial scoring inside format_reward

    Legacy flat list ``[2.0, 1.0]`` still accepted (TRL weights only).
    """
    if raw is None:
        return None, None
    if isinstance(raw, dict):
        w_answer = _first_float(raw.get("answer", 1.0), name="answer")
        fmt_raw = raw.get("format", 1.0)
        w_format = _first_float(fmt_raw, name="format")
        partial: tuple[float, float, float] | None = None
        if isinstance(fmt_raw, (list, tuple)) and len(fmt_raw) >= 4:
            partial = (float(fmt_raw[1]), float(fmt_raw[2]), float(fmt_raw[3]))
        else:
            fp = raw.get("format_partial")
            if isinstance(fp, (list, tuple)) and len(fp) == 3:
                partial = (float(fp[0]), float(fp[1]), float(fp[2]))
        return [w_answer, w_format], partial
    if isinstance(raw, (list, tuple)):
        return [float(x) for x in raw], None
    raise TypeError(f"reward_weights must be dict or list, got {type(raw).__name__}")