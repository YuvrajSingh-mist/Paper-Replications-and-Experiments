"""Partial-credit ``<reasoning>`` / ``<answer>`` tag format reward."""

from __future__ import annotations

import math
import re
from typing import Any

from grpo.rewards.answer import completion_text, parse_answer

_REASONING_TAG = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)
_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)

FORMAT_W_REASONING = 0.4
FORMAT_W_ANSWER_NUMERIC = 0.5
FORMAT_W_EMPTY_TAGS_ONLY = 0.1


def configure_format_partial_weights(reasoning: float, answer_numeric: float, empty_tags: float) -> None:
    """Override partial format credit weights from config."""
    global FORMAT_W_REASONING, FORMAT_W_ANSWER_NUMERIC, FORMAT_W_EMPTY_TAGS_ONLY
    FORMAT_W_REASONING, FORMAT_W_ANSWER_NUMERIC, FORMAT_W_EMPTY_TAGS_ONLY = float(reasoning), float(answer_numeric), float(empty_tags)


def _tag_pair(text: str, pattern: re.Pattern[str]) -> tuple[bool, bool]:
    m = pattern.search(text)
    return (True, bool(m.group(1).strip())) if m else (False, False)


def _answer_tag_has_numeric(text: str) -> bool:
    m = _ANSWER_TAG.search(text)
    return bool(m and m.group(1).strip() and math.isfinite(parse_answer(m.group(0))))


def score_format_reward(text: str) -> float:
    """Score partial ``<reasoning>`` and numeric ``<answer>`` tag compliance."""
    r_present, r_content = _tag_pair(text, _REASONING_TAG)
    a_present, a_content = _tag_pair(text, _ANSWER_TAG)
    if r_present and a_present and not r_content and not a_content:
        return FORMAT_W_EMPTY_TAGS_ONLY
    score = FORMAT_W_REASONING if (r_present and r_content) else 0.0
    if _answer_tag_has_numeric(text):
        score += FORMAT_W_ANSWER_NUMERIC
    return score


def format_reward(
    prompts: list[Any],
    completions: list[Any],
    log_extra: Any | None = None,
    log_metric: Any | None = None,
    **kwargs: Any,
) -> list[float]:
    """Compute partial tag format rewards and log per-axis compliance fractions."""
    rewards, r_tag, r_cnt, a_tag, a_num = [], [], [], [], []
    for completion in completions:
        text = completion_text(completion)
        rp, rc = _tag_pair(text, _REASONING_TAG)
        ap, _ = _tag_pair(text, _ANSWER_TAG)
        rewards.append(score_format_reward(text))
        r_tag.append(1 if rp else 0)
        r_cnt.append(1 if rc else 0)
        a_tag.append(1 if ap else 0)
        a_num.append(1 if _answer_tag_has_numeric(text) else 0)
    if log_extra is not None:
        log_extra("format_reasoning_tag", r_tag)
        log_extra("format_reasoning_content", r_cnt)
        log_extra("format_answer_tag", a_tag)
        log_extra("format_answer_numeric", a_num)
    if log_metric is not None and rewards:
        n = float(len(rewards))
        log_metric("format/reasoning_tag", sum(r_tag) / n)
        log_metric("format/reasoning_content", sum(r_cnt) / n)
        log_metric("format/answer_tag", sum(a_tag) / n)
        log_metric("format/answer_numeric", sum(a_num) / n)
    return rewards
