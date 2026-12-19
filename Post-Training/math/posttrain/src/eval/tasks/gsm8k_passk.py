"""lm-eval ``process_results`` for GSM8K pass@k / pass^k (math-verify)."""

from __future__ import annotations

import math
import re
from typing import Any

from grpo.rewards import score_answer


def _comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return 0.0
    return float(math.comb(n, k))


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Codex)."""
    if n <= 0 or k <= 0 or c <= 0:
        return 0.0
    if k > n:
        k = n
    return 1.0 - _comb(n - c, k) / _comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Unbiased pass^k = P(all k draws correct)."""
    if n <= 0 or k <= 0 or c < k or k > n:
        return 0.0
    return _comb(c, k) / _comb(n, k)


def _gold_number(doc: dict[str, Any]) -> str:
    ans = str(doc.get("answer") or "")
    if "####" in ans:
        return ans.split("####")[-1].strip().replace(",", "")
    m = re.search(r"(-?[$0-9.,]{1,})", ans.replace(",", ""))
    return m.group(1) if m else ans.strip()


def process_results(doc: dict[str, Any], results: list[Any]) -> dict[str, float]:
    """Score k sampled completions; return pass@k and pass^k for this doc.

    ``results[0]`` is a list of ``k`` strings when the task filter is ``take_first_k``.
    """
    preds = results[0] if results else []
    if isinstance(preds, str):
        preds = [preds]
    preds = list(preds)
    gold = _gold_number(doc)
    corrects = []
    for p in preds:
        s = score_answer(str(p), gold)
        corrects.append(bool(s is not None and s >= 0.5))
    n = len(corrects)
    c = sum(1 for x in corrects if x)
    k = n
    return {
        "pass@1": pass_at_k(n, c, 1),
        "pass@k": pass_at_k(n, c, k),
        "pass^k": pass_hat_k(n, c, k),
        "correct_rate": (c / n) if n else 0.0,
    }
