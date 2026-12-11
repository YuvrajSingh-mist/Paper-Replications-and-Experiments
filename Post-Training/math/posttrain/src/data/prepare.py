#!/usr/bin/env python3
"""Download / cache GSM8K and write a small manifest under outputs/data/."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from data.gsm8k import build_gsm8k_grpo_dataset, build_gsm8k_sft_dataset, extract_gsm8k_answer
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = PROJECT_ROOT / "outputs" / "data" / "gsm8k"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="openai/gsm8k")
    parser.add_argument("--subset", default="main")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--save-disk",
        action="store_true",
        help="Also save HF Arrow caches under out/{sft,grpo}/{train,test}",
    )
    args = parser.parse_args()

    out = args.out if args.out.is_absolute() else PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    raw_train = load_dataset(args.dataset, args.subset, split="train")
    raw_test = load_dataset(args.dataset, args.subset, split="test")
    parseable_train = sum(1 for ex in raw_train if extract_gsm8k_answer(ex["answer"]) is not None)
    parseable_test = sum(1 for ex in raw_test if extract_gsm8k_answer(ex["answer"]) is not None)

    sft_train = build_gsm8k_sft_dataset(args.dataset, args.subset, "train")
    sft_test = build_gsm8k_sft_dataset(args.dataset, args.subset, "test")
    grpo_train = build_gsm8k_grpo_dataset(args.dataset, args.subset, "train")

    if args.save_disk:
        (out / "sft").mkdir(parents=True, exist_ok=True)
        (out / "grpo").mkdir(parents=True, exist_ok=True)
        sft_train.save_to_disk(str(out / "sft" / "train"))
        sft_test.save_to_disk(str(out / "sft" / "test"))
        grpo_train.save_to_disk(str(out / "grpo" / "train"))

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": args.dataset,
        "subset": args.subset,
        "raw": {"train": len(raw_train), "test": len(raw_test)},
        "parseable": {"train": parseable_train, "test": parseable_test},
        "sft_rows": {"train": len(sft_train), "test": len(sft_test)},
        "grpo_rows": {"train": len(grpo_train)},
        "saved_to_disk": bool(args.save_disk),
        "out": str(out),
    }
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
