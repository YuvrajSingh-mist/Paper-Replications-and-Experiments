"""GSM8K rewards for TRL GRPO — answer (math-verify) + format (weighted in configs/grpo.yaml)."""

from __future__ import annotations

import logging
import math
import re
from typing import Any

from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

logger = logging.getLogger(__name__)

# Preds may be latex/expr inside <answer>; gold is already a bare GSM8K number string.
_PRED_EXTRACT = [ExprExtractionConfig(), LatexExtractionConfig()]
_GOLD_EXTRACT = [ExprExtractionConfig()]


def _completion_text(completion: Any) -> str:
    """Unwrap TRL completion: str, or chat messages → last assistant content."""
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return str(completion)


def _answer_span(text: str) -> str:
    """Inner <answer>…</answer> if present, else full text."""
    tagged = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL | re.IGNORECASE)
    return tagged.group(1).strip() if tagged else text


def parse_answer(text: str) -> float:
    """Pull a float from <answer>...</answer>, else from the last number in the text.

    Useful for debugging; correctness scoring uses math-verify in ``answer_reward``.
    """
    candidate = _answer_span(text)
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", candidate.replace(",", ""))
    if not nums:
        return float("nan")
    try:
        return float(nums[-1])
    except ValueError:
        return float("nan")


def _answer_correct(pred_text: str, gold: str) -> float | None:
    """1.0 / 0.0 via math-verify; ``None`` if gold cannot be parsed (TRL skips that sample)."""
    gold_s = str(gold).strip()
    pred_s = _answer_span(pred_text)
    try:
        # Gold is already a #### number string from the dataset — parse() is still required
        # because verify() expects sympy objects, not raw floats/strings.
        gold_parsed = parse(
            gold_s,
            extraction_config=_GOLD_EXTRACT,
            extraction_mode="first_match",
        )
        if not gold_parsed:
            return None
        pred_parsed = parse(
            pred_s,
            extraction_config=_PRED_EXTRACT,
            extraction_mode="first_match",
        )
        if not pred_parsed:
            return 0.0
        return 1.0 if verify(gold_parsed, pred_parsed, timeout_seconds=5) else 0.0
    except Exception as e:  # noqa: BLE001 — never crash the reward batch
        logger.debug("math-verify failed gold=%r pred=%r: %s", gold_s, pred_s[:80], e)
        return None


_REASONING_TAG = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)
_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)

# Partial format credit (max 0.9 = reasoning tag + numeric inside <answer>).
FORMAT_W_REASONING = 0.4
FORMAT_W_ANSWER_NUMERIC = 0.5
FORMAT_W_EMPTY_TAGS_ONLY = 0.1


def configure_format_partial_weights(
    reasoning: float,
    answer_numeric: float,
    empty_tags: float,
) -> None:
    """Override partial format scores from ``grpo.reward_weights.format`` tail."""
    global FORMAT_W_REASONING, FORMAT_W_ANSWER_NUMERIC, FORMAT_W_EMPTY_TAGS_ONLY
    FORMAT_W_REASONING = float(reasoning)
    FORMAT_W_ANSWER_NUMERIC = float(answer_numeric)
    FORMAT_W_EMPTY_TAGS_ONLY = float(empty_tags)


def _tag_pair(text: str, pattern: re.Pattern[str]) -> tuple[bool, bool]:
    """Return ``(opening_and_closing_present, inner_has_any_content)``."""
    m = pattern.search(text)
    if not m:
        return False, False
    return True, bool(m.group(1).strip())


def _answer_tag_has_numeric(text: str) -> bool:
    """True when ``<answer>`` exists and its inner text contains a parseable number."""
    m = _ANSWER_TAG.search(text)
    if not m or not m.group(1).strip():
        return False
    return math.isfinite(parse_answer(m.group(0)))


def score_format_reward(text: str) -> float:
    """Tag format score (correctness is separate ``answer_reward``).

    - ``<reasoning>`` pair with non-empty inner text → +0.4
    - ``<answer>`` pair with a numeric value inside → +0.5
    - Both pairs present but *empty* inside → 0.1 total (shell tags only)
    - Otherwise → sum of qualifying components (max 0.9)
    """
    r_present, r_content = _tag_pair(text, _REASONING_TAG)
    a_present, a_content = _tag_pair(text, _ANSWER_TAG)

    if r_present and a_present and not r_content and not a_content:
        return FORMAT_W_EMPTY_TAGS_ONLY

    score = 0.0
    if r_present and r_content:
        score += FORMAT_W_REASONING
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
    """Partial credit for ``<reasoning>`` / ``<answer>`` tags (see ``score_format_reward``).

    When TRL passes ``log_extra`` / ``log_metric``, logs per-row flags to the
    completions table and batch fractions to Trackio/W&B scalar metrics.

    Returns:
        One float per completion in ``[0.0, 0.9]`` (0, 0.1, 0.4, 0.5, or 0.9 typical).
    """
    rewards: list[float] = []
    reasoning_tag: list[int] = []
    reasoning_content: list[int] = []
    answer_tag: list[int] = []
    answer_numeric: list[int] = []
    for completion in completions:
        text = _completion_text(completion)
        r_present, r_content = _tag_pair(text, _REASONING_TAG)
        a_present, _ = _tag_pair(text, _ANSWER_TAG)
        rewards.append(score_format_reward(text))
        reasoning_tag.append(1 if r_present else 0)
        reasoning_content.append(1 if r_content else 0)
        answer_tag.append(1 if a_present else 0)
        answer_numeric.append(1 if _answer_tag_has_numeric(text) else 0)
    if log_extra is not None:
        log_extra("format_reasoning_tag", reasoning_tag)
        log_extra("format_reasoning_content", reasoning_content)
        log_extra("format_answer_tag", answer_tag)
        log_extra("format_answer_numeric", answer_numeric)
    if log_metric is not None and rewards:
        n = float(len(rewards))
        log_metric("format/reasoning_tag", sum(reasoning_tag) / n)
        log_metric("format/reasoning_content", sum(reasoning_content) / n)
        log_metric("format/answer_tag", sum(answer_tag) / n)
        log_metric("format/answer_numeric", sum(answer_numeric) / n)
    return rewards


def score_answer(pred_text: str, gold: str) -> float | None:
    """math-verify correctness for audits/tests.

    Returns:
        ``1.0`` / ``0.0``, or ``None`` when gold does not parse (same as ``answer_reward``).
    """
    return _answer_correct(pred_text, gold)


def answer_reward(
    prompts: list[Any],
    completions: list[Any],
    answer: list[str],
    log_extra: Any | None = None,
    log_metric: Any | None = None,
    **kwargs: Any,
) -> list[float | None]:
    """math-verify correctness; ``None`` when gold is unparseable (excluded by TRL).

    Logs ``gold`` + ``extracted`` into the completions table via ``log_extra``, and
    reuses ``eval.tasks.gsm8k_passk.pass_at_k`` to log ``pass@1`` and
    ``answer/strict_tag`` scalar metrics via ``log_metric`` for Trackio/W&B.

    Returns:
        Per-completion reward: ``1.0``, ``0.0``, or ``None`` (unparseable gold — TRL skips that row).
    """
    rewards: list[float | None] = []
    golds: list[str] = []
    extracted: list[str] = []
    pass1_scores: list[float] = []
    strict_tag_scores: list[float] = []
    pass_at_k = None
    if log_metric is not None:
        from eval.tasks.gsm8k_passk import pass_at_k as _pass_at_k

        pass_at_k = _pass_at_k

    for completion, gold in zip(completions, answer, strict=True):
        text = _completion_text(completion)
        gold_s = str(gold).strip()
        span = _answer_span(text)
        golds.append(gold_s)
        extracted.append(span)
        r = _answer_correct(text, gold_s)
        rewards.append(r)
        if pass_at_k is not None and r is not None:
            correct = 1 if r >= 0.5 else 0
            pass1_scores.append(pass_at_k(1, correct, 1))
            has_tag = bool(_ANSWER_TAG.search(text))
            strict_tag_scores.append(1.0 if (has_tag and correct) else 0.0)
    if log_extra is not None:
        log_extra("gold", golds)
        log_extra("extracted", extracted)
    if log_metric is not None and pass1_scores:
        n = float(len(pass1_scores))
        log_metric("pass@1", sum(pass1_scores) / n)
        log_metric("answer/strict_tag", sum(strict_tag_scores) / n)
    return rewards
