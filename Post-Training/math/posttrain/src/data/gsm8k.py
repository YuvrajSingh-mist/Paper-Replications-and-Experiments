"""GSM8K builders shared by SFT, GRPO, and eval prompts."""

from __future__ import annotations

import random
import re
from typing import Any

from datasets import Dataset, load_dataset

SYSTEM_PROMPT = (
    "You are an assistant expert at solving math problems. "
    "Think step by step inside <reasoning>...</reasoning>, then put the final numeric "
    "answer inside <answer>...</answer>."
)


def extract_gsm8k_answer(answer: str) -> str | None:
    """Final numeric answer from a GSM8K gold string (after ####).

    Returns:
        Stripped numeric string, or ``None`` if no ``####`` / ``###`` suffix.
    """
    match = re.search(r"####\s*(.+)\s*$", answer.strip())
    if not match:
        match = re.search(r"###\s*(.+)\s*$", answer.strip())
    if not match:
        return None
    return match.group(1).strip().replace(",", "")


def _split_gsm8k_answer(answer: str) -> tuple[str, str] | None:
    """Return (reasoning, final_answer) from a GSM8K gold string."""
    match = re.search(r"####\s*(.+)\s*$", answer.strip())
    if not match:
        match = re.search(r"###\s*(.+)\s*$", answer.strip())
    if not match:
        return None
    final = match.group(1).strip().replace(",", "")
    reasoning = answer[: match.start()].strip()
    return reasoning, final


def _assistant_content(reasoning: str, final: str) -> str:
    return f"<reasoning>\n{reasoning}\n</reasoning>\n<answer>{final}</answer>"


def _to_sft_messages(
    question: str,
    reasoning: str,
    final: str,
    demos: list[tuple[str, str, str]] | None = None,
) -> list[dict[str, str]]:
    """SFT chat: system + optional few-shot (user/assistant) turns + target Q/A."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for dq, dr, df in demos or []:
        messages.append({"role": "user", "content": dq})
        messages.append({"role": "assistant", "content": _assistant_content(dr, df)})
    messages.append({"role": "user", "content": question})
    messages.append({"role": "assistant", "content": _assistant_content(reasoning, final)})
    return messages


def _parse_split(
    dataset_name: str,
    subset: str,
    split: str,
) -> list[tuple[str, str, str]]:
    raw = load_dataset(dataset_name, subset, split=split)
    rows: list[tuple[str, str, str]] = []
    for ex in raw:
        parsed = _split_gsm8k_answer(ex["answer"])
        if parsed is None:
            continue
        reasoning, final = parsed
        rows.append((ex["question"], reasoning, final))
    return rows


def _pick_demo_indices(n_pool: int, exclude: int | None, k: int, seed: int, row_key: int) -> list[int]:
    """Deterministic k demos from pool; ``row_key`` makes each target independent under seed."""
    if k <= 0:
        return []
    if n_pool <= 0:
        raise ValueError("few-shot pool is empty")
    rng = random.Random(f"{seed}:{row_key}")
    pool = list(range(n_pool))
    if exclude is not None and 0 <= exclude < n_pool:
        pool.pop(exclude)
    if k > len(pool):
        raise ValueError(f"need {k} demos but pool has only {len(pool)} after exclude")
    return rng.sample(pool, k)


def build_gsm8k_sft_dataset(
    dataset_name: str = "openai/gsm8k",
    subset: str = "main",
    split: str = "train",
    max_samples: int | None = None,
    num_fewshot: int = 0,
    fewshot_seed: int = 7,
    fewshot_pool_split: str | None = None,
) -> Dataset:
    """Conversational SFT rows. ``max_samples`` = first N parseable targets (HF order).

    When ``num_fewshot>0``, prepends k gold demo turns (seed=``fewshot_seed``).
    Demo pool defaults to the same split; for test targets pass ``fewshot_pool_split="train"``.

    Returns:
        HF ``Dataset`` with one column ``messages`` (chat turns for SFT).
    """
    targets = _parse_split(dataset_name, subset, split)
    same_pool = fewshot_pool_split is None or fewshot_pool_split == split
    if num_fewshot > 0 and not same_pool:
        pool = _parse_split(dataset_name, subset, fewshot_pool_split)
    else:
        pool = targets

    rows: list[dict[str, Any]] = []
    for i, (q, reasoning, final) in enumerate(targets):
        demos: list[tuple[str, str, str]] = []
        if num_fewshot > 0:
            exclude = i if same_pool else None
            idxs = _pick_demo_indices(len(pool), exclude, int(num_fewshot), int(fewshot_seed), i)
            demos = [pool[j] for j in idxs]
        rows.append({"messages": _to_sft_messages(q, reasoning, final, demos=demos)})
        if max_samples is not None and len(rows) >= max_samples:
            break
    return Dataset.from_list(rows)


def build_gsm8k_grpo_dataset(
    dataset_name: str = "openai/gsm8k",
    subset: str = "main",
    split: str = "train",
    max_samples: int | None = None,
) -> Dataset:
    """GRPO rows: chat ``prompt`` + numeric ``answer`` gold.

    Returns:
        HF ``Dataset`` columns ``prompt`` (list of role/content dicts) and ``answer`` (str).
    """
    raw = load_dataset(dataset_name, subset, split=split)
    rows: list[dict[str, Any]] = []
    for ex in raw:
        gold = extract_gsm8k_answer(ex["answer"])
        if gold is None:
            continue
        rows.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": ex["question"]},
                ],
                "answer": gold,
            }
        )
        if max_samples is not None and len(rows) >= max_samples:
            break
    return Dataset.from_list(rows)
