#!/usr/bin/env python3
"""Audit math-verify ``parse`` on GSM8K gold answers (train/test).

Runs the same gold ``parse()`` path as ``answer_reward``. Reports how many
golds parse cleanly vs would return ``None`` (the ``if not gold_parsed`` branch).
Also injects a synthetic bad gold to prove that branch fires.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from math_verify import ExprExtractionConfig, parse

from common.helpers import PROJECT_ROOT, load_config, resolve_path
from data.gsm8k import build_gsm8k_grpo_dataset
from grpo.rewards import score_answer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("grpo.audit_gold")

_GOLD_EXTRACT = [ExprExtractionConfig()]


def _parse_gold(gold: str) -> bool:
    parsed = parse(
        str(gold).strip(),
        extraction_config=_GOLD_EXTRACT,
        extraction_mode="first_match",
    )
    return bool(parsed)


def audit_split(split: str, *, max_samples: int | None, dataset_name: str, subset: str) -> dict:
    """Count how many GRPO ``answer`` golds parse with math-verify (same path as ``answer_reward``).

    Returns:
        Summary dict: ``n``, ``parsed_ok``, ``parsed_fail``, ``fail_rate``, ``failures`` (sample).
    """
    ds = build_gsm8k_grpo_dataset(
        dataset_name=dataset_name,
        subset=subset,
        split=split,
        max_samples=max_samples,
    )
    ok = 0
    bad: list[dict] = []
    for i, row in enumerate(ds):
        gold = str(row["answer"])
        if _parse_gold(gold):
            ok += 1
        else:
            bad.append({"index": i, "gold": gold})
    return {
        "split": split,
        "n": len(ds),
        "parsed_ok": ok,
        "parsed_fail": len(bad),
        "fail_rate": len(bad) / max(len(ds), 1),
        "failures": bad[:50],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "grpo.yaml")
    parser.add_argument("--split", type=str, default="train", choices=("train", "test"))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = cfg["data"]
    report = audit_split(
        args.split,
        max_samples=args.max_samples,
        dataset_name=data["dataset_name"],
        subset=data.get("subset", "main"),
    )

    # Prove the None / ``if not gold_parsed`` path in score_answer.
    none_score = score_answer("<answer>42</answer>", "")
    bogus_score = score_answer("<answer>42</answer>", "<<<not-a-number>>>")
    report["none_branch_checks"] = {
        "empty_gold_returns_none": none_score is None,
        "bogus_gold_returns_none": bogus_score is None,
        "empty_gold_score": none_score,
        "bogus_gold_score": bogus_score,
    }
    # Sanity: a normal gold should score 1.0 against matching pred.
    if report["n"] > 0:
        ds = build_gsm8k_grpo_dataset(
            dataset_name=data["dataset_name"],
            subset=data.get("subset", "main"),
            split=args.split,
            max_samples=1,
        )
        g0 = str(ds[0]["answer"])
        match = score_answer(f"<answer>{g0}</answer>", g0)
        report["none_branch_checks"]["matching_pred_score"] = match

    out = resolve_path(args.out) if args.out else resolve_path(f"outputs/grpo_gold_audit_{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    logger.info(
        "%s: %d/%d golds parse ok (fail=%d)  none_branch empty=%s bogus=%s → %s",
        args.split,
        report["parsed_ok"],
        report["n"],
        report["parsed_fail"],
        report["none_branch_checks"]["empty_gold_returns_none"],
        report["none_branch_checks"]["bogus_gold_returns_none"],
        out,
    )
    if not report["none_branch_checks"]["empty_gold_returns_none"]:
        raise SystemExit("expected score_answer(..., '') is None")


if __name__ == "__main__":
    main()
