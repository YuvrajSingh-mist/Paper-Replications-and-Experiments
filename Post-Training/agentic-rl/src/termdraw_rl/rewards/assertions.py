# Fast structural reward from TermDraw assertions.json (no LLM judge).
"""Good enough for SFT/GRPO loops; official scoring still uses the DeepEval judge."""

from __future__ import annotations

import json
import re
from typing import Any


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        t = "\n".join(lines)
    return t


def _label_present(ascii_text: str, label: str) -> bool:
    # Allow flexible whitespace inside boxes.
    compact = re.sub(r"\s+", " ", ascii_text)
    return label in ascii_text or label in compact


def _edge_hint_present(ascii_text: str, src: str, dst: str) -> bool:
    """Cheap edge check: both labels exist and some arrow glyph appears."""
    if not (_label_present(ascii_text, src) and _label_present(ascii_text, dst)):
        return False
    return bool(re.search(r"(<-+>|-+>|<--+|→|⇒|\|)", ascii_text))


def score_ascii(ascii_text: str, assertions: dict[str, Any]) -> dict[str, float]:
    """Return component scores in [0, 1] and a combined reward."""
    text = _strip_fences(ascii_text or "")
    required = list(assertions.get("required_labels") or [])
    forbidden = list(assertions.get("forbidden_labels") or [])
    edges = list(assertions.get("required_edges") or [])

    label_hits = sum(1 for lab in required if _label_present(text, lab)) if required else 1
    label_score = label_hits / max(len(required), 1)

    forbid_hits = sum(1 for lab in forbidden if _label_present(text, lab))
    forbid_penalty = forbid_hits / max(len(forbidden), 1) if forbidden else 0.0

    edge_hits = 0
    for e in edges:
        src, dst = e.get("from", ""), e.get("to", "")
        if src and dst and _edge_hint_present(text, src, dst):
            edge_hits += 1
    edge_score = edge_hits / max(len(edges), 1) if edges else 1.0

    # Editing: preserved elements must still appear.
    editing = assertions.get("editing") or {}
    preserved = list(editing.get("preserved_elements") or assertions.get("preserved_elements") or [])
    if preserved:
        pres_hits = sum(1 for lab in preserved if _label_present(text, lab))
        preserve_score = pres_hits / len(preserved)
    else:
        preserve_score = 1.0

    reward = (
        0.45 * label_score
        + 0.35 * edge_score
        + 0.20 * preserve_score
        - 0.25 * forbid_penalty
    )
    reward = float(max(0.0, min(1.0, reward)))
    return {
        "reward": reward,
        "label_score": float(label_score),
        "edge_score": float(edge_score),
        "preserve_score": float(preserve_score),
        "forbid_penalty": float(forbid_penalty),
    }


def structural_reward(completions, assertions_json=None, **kwargs) -> list[float]:
    """TRL GRPO reward_func: score each completion against per-row assertions."""
    rewards: list[float] = []
    # assertions_json is a column from the dataset (list aligned with completions).
    if assertions_json is None:
        assertions_json = kwargs.get("assertions_json")
    if assertions_json is None:
        return [0.0] * len(completions)

    for i, completion in enumerate(completions):
        if isinstance(completion, list):
            # chat-style completion messages
            text = completion[-1]["content"] if completion else ""
        else:
            text = str(completion)
        raw = assertions_json[i]
        assertions = json.loads(raw) if isinstance(raw, str) else raw
        rewards.append(score_ascii(text, assertions)["reward"])
    return rewards
