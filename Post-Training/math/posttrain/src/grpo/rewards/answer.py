"""Math-verify answer correctness reward and span extraction."""

from __future__ import annotations

import logging
import re
from typing import Any

from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

logger = logging.getLogger(__name__)

_PRED_EXTRACT = [ExprExtractionConfig(), LatexExtractionConfig()]
_GOLD_EXTRACT = [ExprExtractionConfig()]
_ANSWER_SPAN_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def completion_text(completion: Any) -> str:
    """Unwrap TRL completion string or chat message list."""
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return str(completion)


def answer_span(text: str) -> str:
    """Return inner ``<answer>…</answer>`` text if present, else full text."""
    tagged = _ANSWER_SPAN_RE.search(text)
    return tagged.group(1).strip() if tagged else text


def parse_answer(text: str) -> float:
    """Extract the last float from ``<answer>…</answer>`` or full text."""
    candidate = answer_span(text)
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", candidate.replace(",", ""))
    if not nums:
        return float("nan")
    try:
        return float(nums[-1])
    except ValueError:
        return float("nan")


def score_answer(pred_text: str, gold: str) -> float | None:
    """Return ``1.0``/``0.0`` via math-verify, or ``None`` if gold cannot parse."""
    gold_s = str(gold).strip()
    pred_s = answer_span(pred_text)
    try:
        gold_parsed = parse(gold_s, extraction_config=_GOLD_EXTRACT, extraction_mode="first_match")
        if not gold_parsed:
            return None
        pred_parsed = parse(pred_s, extraction_config=_PRED_EXTRACT, extraction_mode="first_match")
        if not pred_parsed:
            return 0.0
        return 1.0 if verify(gold_parsed, pred_parsed, timeout_seconds=5) else 0.0
    except Exception as e:  # noqa: BLE001
        logger.debug("math-verify failed gold=%r pred=%r: %s", gold_s, pred_s[:80], e)
        return None


def answer_reward(
    prompts: list[Any],
    completions: list[Any],
    answer: list[str],
    log_extra: Any | None = None,
    log_metric: Any | None = None,
    **kwargs: Any,
) -> list[float | None]:
    """Score math-verify correctness and log ``pass@1`` and ``answer/strict_tag``."""
    rewards: list[float | None] = []
    golds, extracted, pass1_scores, strict_scores = [], [], [], []
    trainer_obj = getattr(log_metric, "__self__", None)
    is_eval = trainer_obj is not None and not bool(getattr(getattr(trainer_obj, "model", None), "training", True))
    pass_at_k = None
    if log_metric is not None and is_eval:
        from eval.tasks.gsm8k_passk import pass_at_k as _pass_at_k

        pass_at_k = _pass_at_k

    for completion, gold in zip(completions, answer, strict=True):
        text, gold_s = completion_text(completion), str(gold).strip()
        golds.append(gold_s)
        extracted.append(answer_span(text))
        r = score_answer(text, gold_s)
        rewards.append(r)
        if pass_at_k is not None and r is not None:
            correct = 1 if r >= 0.5 else 0
            pass1_scores.append(pass_at_k(1, correct, 1))
            strict_scores.append(1.0 if (_ANSWER_TAG_RE.search(text) and correct) else 0.0)
    if log_extra is not None:
        log_extra("gold", golds)
        log_extra("extracted", extracted)
    if log_metric is not None and pass1_scores:
        n = float(len(pass1_scores))
        log_metric("pass@1", sum(pass1_scores) / n)
        log_metric("answer/strict_tag", sum(strict_scores) / n)
    return rewards
