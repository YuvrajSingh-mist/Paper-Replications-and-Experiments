#!/usr/bin/env python3
"""Sync verified GSM8K scores into WORKLOG.md + COMPARE (never invent scores).

Updates the marked block:
  <!-- AUTO:GSM8K_H2H --> … <!-- /AUTO:GSM8K_H2H -->

Call after every finished eval (FT / LoRA / GRPO).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

# allow `uv run python scripts/sync_…` from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_gsm8k_compare_table import MODELS, collect_model  # noqa: E402

BEGIN = "<!-- AUTO:GSM8K_H2H -->"
END = "<!-- /AUTO:GSM8K_H2H -->"


def _mean_std(xs: list[float]) -> str:
    if not xs:
        return "—"
    if len(xs) == 1:
        return f"{xs[0]:.4f}"
    return f"{statistics.mean(xs):.4f}±{statistics.stdev(xs):.4f}"


def _proper_from_summary(root: Path, k: int) -> str | None:
    summary = root / "SUMMARY.md"
    if not summary.is_file():
        return None
    lines = summary.read_text().splitlines()
    # Find header with k= columns
    header_idx = None
    ks: list[int] = []
    for i, line in enumerate(lines):
        if line.startswith("| Pattern |") and "k=" in line:
            header_idx = i
            ks = [int(m) for m in re.findall(r"k=(\d+)", line)]
            break
    if header_idx is None or k not in ks:
        # single-k table: "| Pattern | k=0 |" or just one numeric col
        for i, line in enumerate(lines):
            if line.startswith("| Pattern |"):
                header_idx = i
                m = re.search(r"k=(\d+)", line)
                ks = [int(m.group(1))] if m else [0]
                break
    if header_idx is None or k not in ks:
        return None
    col = ks.index(k) + 1  # after Pattern
    for line in lines[header_idx + 2 :]:
        if not line.startswith("|"):
            break
        if "Proper format" not in line:
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) > col:
            return parts[col]
    return None


def _proper_from_answers(root: Path, k: int) -> str | None:
    rates: list[float] = []
    for shard in sorted(root.glob(f"gsm8k-k{k}-s*")):
        hits = list(shard.rglob("answers_gsm8k.json"))
        if not hits:
            continue
        data = json.loads(hits[0].read_text())
        resps: list[str] = []
        if isinstance(data, list):
            for row in data:
                if not isinstance(row, dict):
                    continue
                r = row.get("filtered_resps") or row.get("resps")
                if isinstance(r, list) and r:
                    cell = r[0]
                    resps.append(cell[0] if isinstance(cell, list) else str(cell))
                elif isinstance(row.get("response"), str):
                    resps.append(row["response"])
        if not resps:
            continue
        proper = sum(
            1
            for t in resps
            if re.search(r"<reasoning>.*?</reasoning>", t, re.I | re.S)
            and re.search(r"<answer>.*?</answer>", t, re.I | re.S)
        )
        rates.append(100.0 * proper / len(resps))
    if not rates:
        return None
    if len(rates) == 1:
        return f"{rates[0]:.1f}%"
    return f"{statistics.mean(rates):.1f}±{statistics.stdev(rates):.1f}%"


def proper_tags(root: Path, k: int) -> str:
    return _proper_from_summary(root, k) or _proper_from_answers(root, k) or "—"


def render_h2h(seeds: list[int]) -> str:
    plan = [
        ("Base Instruct", MODELS[0], 0, False),
        ("Base Instruct", MODELS[0], 5, False),
        ("**SFT full-FT** (`final/`)", MODELS[1], 0, True),
        ("SFT LoRA (`final/`)", MODELS[2], 0, False),
        ("GRPO full-FT", MODELS[3], 0, False),
        ("GRPO LoRA", MODELS[4], 0, False),
    ]
    lines = [
        BEGIN,
        "",
        "### Head-to-head (verified) — structure floor vs few-shot anchor",
        "",
        "| Model | k | strict mean±std | flex mean±std | proper tags % |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, meta, k, emphasize in plan:
        data = collect_model(Path(meta["root"]))
        s_vals = [data.get(k, {}).get("strict", {})[s] for s in seeds if s in data.get(k, {}).get("strict", {})]
        f_vals = [data.get(k, {}).get("flex", {})[s] for s in seeds if s in data.get(k, {}).get("flex", {})]
        if not s_vals:
            lines.append(f"| {label} | {k} | — | — | — |")
            continue
        s, f = _mean_std(s_vals), _mean_std(f_vals)
        fmt = proper_tags(Path(meta["root"]), k)
        k_cell = f"**{k}**" if (emphasize or k == 5) else str(k)
        if emphasize:
            lines.append(f"| {label} | {k_cell} | **{s}** | **{f}** | **{fmt}** |")
        else:
            lines.append(f"| {label} | {k_cell} | {s} | {f} | {fmt} |")
    lines += [
        "",
        f"_Auto-synced from verified `results_*.json` · seeds {seeds}_",
        "",
        END,
    ]
    return "\n".join(lines)


def upsert_worklog(block: str, worklog: Path) -> None:
    text = worklog.read_text()
    if BEGIN in text and END in text:
        text = re.sub(
            re.escape(BEGIN) + r".*?" + re.escape(END),
            block.strip(),
            text,
            count=1,
            flags=re.DOTALL,
        )
    else:
        raise SystemExit(f"missing {BEGIN} / {END} markers in {worklog}")
    worklog.write_text(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worklog", type=Path, default=Path("WORKLOG.md"))
    ap.add_argument("--compare-out", type=Path, default=Path("outputs/lm_eval/COMPARE_GSM8K.md"))
    ap.add_argument("--seeds", default="7,42,1234")
    ap.add_argument("--skip-compare", action="store_true")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    if not args.skip_compare:
        sys.argv = ["build_gsm8k_compare_table.py", "--out", str(args.compare_out)]
        from build_gsm8k_compare_table import main as compare_main

        compare_main()

    upsert_worklog(render_h2h(seeds), args.worklog)
    print(f"updated {args.worklog} H2H + {args.compare_out}")


if __name__ == "__main__":
    main()
