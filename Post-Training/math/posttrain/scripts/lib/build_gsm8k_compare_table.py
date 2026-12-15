#!/usr/bin/env python3
"""Build a multi-model GSM8K comparison table from verified lm-eval shards only.

Reads existing results_*.json under each model's OUT_ROOT. Never invents scores.
Missing models/shards are marked pending/N/A.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

MODELS = [
    {
        "key": "base",
        "label": "Base Instruct",
        "root": "outputs/lm_eval/SmolLM2-360M-Instruct-reasoning-gsm8k-k1-5-3seeds",
        "checkpoint": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "notes": "no FT",
    },
    {
        "key": "sft_full",
        "label": "SFT full-FT @512 (best ckpt)",
        "root": "outputs/lm_eval/mathy-sft-full-k0-gsm8k-k0-3seeds",
        "checkpoint": "outputs/sft-gsm8k-full-k0/final",
        "notes": "Optuna pack512 → full-FT k=0; load_best_model_at_end",
    },
    {
        "key": "sft_lora",
        "label": "SFT LoRA (best ckpt)",
        "root": "outputs/lm_eval/mathy-sft-lora-gsm8k-k0-5-3seeds",
        "checkpoint": "outputs/sft-lora-gsm8k-full/final",
        "notes": "Optuna best lr≈2.61e-4 r=16 α=128; eval k=0",
    },
    {
        "key": "grpo_full",
        "label": "GRPO full-FT",
        "root": "outputs/lm_eval/mathy-grpo-full-gsm8k-k0-5-3seeds",
        "checkpoint": "outputs/grpo-gsm8k-full/final",
        "notes": "not trained yet",
    },
    {
        "key": "grpo_lora",
        "label": "GRPO LoRA",
        "root": "outputs/lm_eval/mathy-grpo-lora-gsm8k-k0-5-3seeds",
        "checkpoint": "outputs/grpo-lora-gsm8k/final",
        "notes": "not trained yet",
    },
]


def _mean_std(xs: list[float]) -> str:
    if not xs:
        return "—"
    if len(xs) == 1:
        return f"{xs[0]:.4f}"
    return f"{statistics.mean(xs):.4f}±{statistics.stdev(xs):.4f}"


def collect_model(root: Path) -> dict[int, dict[str, dict[int, float]]]:
    """k -> metric -> seed -> value."""
    out: dict[int, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    if not root.is_dir():
        return out
    for shard in sorted(root.glob("gsm8k-k*-s*")):
        m = re.match(r"gsm8k-k(\d+)-s(\d+)$", shard.name)
        if not m:
            continue
        k, seed = int(m.group(1)), int(m.group(2))
        hits = list(shard.rglob("results_*.json"))
        if not hits:
            continue
        r = json.loads(hits[0].read_text())
        metrics = (r.get("results") or {}).get("gsm8k") or {}
        flex = metrics.get("exact_match,flexible-extract")
        strict = metrics.get("exact_match,strict-match")
        if flex is None or strict is None:
            continue
        out[k]["flex"][seed] = float(flex)
        out[k]["strict"][seed] = float(strict)
    return out


def render(models_data: list[tuple[dict, dict]], ks: list[int], seeds: list[int]) -> str:
    lines: list[str] = []
    lines.append("# GSM8K test comparison (verified shards only)")
    lines.append("")
    lines.append("All scores from `results_*.json`. Empty / — = not run yet (not estimated).")
    lines.append("")
    lines.append("## Checkpoints")
    lines.append("")
    lines.append("| Model | Checkpoint path | Notes |")
    lines.append("| --- | --- | --- |")
    for meta, _ in models_data:
        ckpt = meta["checkpoint"]
        exists = Path(ckpt).exists() if not ckpt.startswith("HuggingFace") else True
        mark = "✓" if exists else "✗ missing"
        lines.append(f"| {meta['label']} | `{ckpt}` ({mark}) | {meta['notes']} |")
    lines.append("")

    for k in ks:
        lines.append(f"## k={k}")
        lines.append("")
        # per-seed
        hdr = "| Model | " + " | ".join(f"strict s={s}" for s in seeds) + " | strict mean±std | " + " | ".join(f"flex s={s}" for s in seeds) + " | flex mean±std |"
        sep = "| --- | " + " | ".join("---:" for _ in seeds) + " | ---: | " + " | ".join("---:" for _ in seeds) + " | ---:"
        lines += [hdr, sep]
        for meta, data in models_data:
            strict_by_seed = data.get(k, {}).get("strict", {})
            flex_by_seed = data.get(k, {}).get("flex", {})
            s_cells = [f"{strict_by_seed[s]:.4f}" if s in strict_by_seed else "—" for s in seeds]
            f_cells = [f"{flex_by_seed[s]:.4f}" if s in flex_by_seed else "—" for s in seeds]
            s_vals = [strict_by_seed[s] for s in seeds if s in strict_by_seed]
            f_vals = [flex_by_seed[s] for s in seeds if s in flex_by_seed]
            lines.append(
                f"| {meta['label']} | "
                + " | ".join(s_cells)
                + f" | {_mean_std(s_vals)} | "
                + " | ".join(f_cells)
                + f" | {_mean_std(f_vals)} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/lm_eval/COMPARE_GSM8K.md"))
    ap.add_argument("--ks", default="0,1,2,3,4,5")
    ap.add_argument("--seeds", default="7,42,1234")
    args = ap.parse_args()
    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    models_data = []
    for meta in MODELS:
        data = collect_model(Path(meta["root"]))
        n = sum(len(v.get("strict", {})) for v in data.values())
        print(f"{meta['key']}: {n} seed-cells under {meta['root']}")
        models_data.append((meta, data))
    text = render(models_data, ks, seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
