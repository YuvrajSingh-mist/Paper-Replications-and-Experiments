"""GSM8K rewards for TRL GRPO — answer + format (weighted in configs/grpo.yaml)."""

from __future__ import annotations

import math
import re
from typing import Any


def _completion_text(completion: Any) -> str:
    """Unwrap TRL completion: str, or chat messages → last assistant content."""
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return str(completion)


def parse_answer(text: str) -> float:
    """Pull a float from <answer>...</answer>, else from the last number in the text."""
    tagged = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL | re.IGNORECASE)
    candidate = tagged.group(1) if tagged else text
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", candidate.replace(",", ""))
    if not nums:
        return float("nan")
    try:
        return float(nums[-1])
    except ValueError:
        return float("nan")


def _reasoning_ok(text: str) -> bool:
    m = re.search(r"<reasoning>(.*?)</reasoning>", text, re.DOTALL | re.IGNORECASE)
    return bool(m and m.group(1).strip())


def _answer_tag_ok(text: str) -> bool:
    return bool(re.search(r"<answer>\s*.*?\s*</answer>", text, re.DOTALL | re.IGNORECASE))


def format_reward(
    prompts: list[Any],
    completions: list[Any],
    **kwargs: Any,
) -> list[float]:
    """1.0 if non-empty <reasoning>…</reasoning> and <answer>…</answer> with a parseable number."""
    rewards: list[float] = []
    for completion in completions:
        text = _completion_text(completion)
        ok = _reasoning_ok(text) and _answer_tag_ok(text) and math.isfinite(parse_answer(text))
        rewards.append(1.0 if ok else 0.0)
    return rewards


def answer_reward(
    prompts: list[Any],
    completions: list[Any],
    answer: list[str],
    **kwargs: Any,
) -> list[float]:
    """1.0 if the parsed numeric answer matches the GSM8K gold (abs_tol=1e-6)."""
    rewards: list[float] = []
    for completion, gold in zip(completions, answer, strict=True):
        text = _completion_text(completion)
        try:
            gold_f = float(str(gold).replace(",", ""))
        except ValueError:
            gold_f = float("nan")
        pred = parse_answer(text)
        correct = (
            math.isfinite(pred)
            and math.isfinite(gold_f)
            and math.isclose(pred, gold_f, abs_tol=1e-6)
        )
        rewards.append(1.0 if correct else 0.0)
    return rewards
