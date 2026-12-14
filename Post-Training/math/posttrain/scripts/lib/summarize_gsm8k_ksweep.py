#!/usr/bin/env python3
"""Rebuild SUMMARY.md for a GSM8K k×seed lm-eval tree (flex/strict + format rates)."""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

RE_REASONING = re.compile(r"<reasoning>\s*.*?\s*</reasoning>", re.DOTALL | re.IGNORECASE)
RE_ANSWER = re.compile(r"<answer>\s*.*?\s*</answer>", re.DOTALL | re.IGNORECASE)
RE_OPEN_R = re.compile(r"<reasoning>", re.IGNORECASE)
RE_CLOSE_R = re.compile(r"</reasoning>", re.IGNORECASE)
RE_OPEN_A = re.compile(r"<answer>", re.IGNORECASE)
RE_CLOSE_A = re.compile(r"</answer>", re.IGNORECASE)


def _mean_std(xs: list[float]) -> str:
    if not xs:
        return "—"
    if len(xs) == 1:
        return f"{xs[0]:.4f}"
    return f"{statistics.mean(xs):.4f}±{statistics.stdev(xs):.4f}"


def _mean_std_pct(xs: list[float]) -> str:
    if not xs:
        return "—"
    if len(xs) == 1:
        return f"{100 * xs[0]:.1f}%"
    return f"{100 * statistics.mean(xs):.1f}±{100 * statistics.stdev(xs):.1f}%"


def format_stats(responses: list[str]) -> dict[str, float]:
    n = max(len(responses), 1)
    both_r = both_a = proper = prose = open_never = close_no_open = 0
    for text in responses:
        t = text or ""
        has_r = bool(RE_REASONING.search(t))
        has_a = bool(RE_ANSWER.search(t))
        if has_r:
            both_r += 1
        if has_a:
            both_a += 1
        if has_r and has_a:
            proper += 1
        open_r, close_r = bool(RE_OPEN_R.search(t)), bool(RE_CLOSE_R.search(t))
        open_a, close_a = bool(RE_OPEN_A.search(t)), bool(RE_CLOSE_A.search(t))
        if (open_r and not close_r) or (open_a and not close_a):
            open_never += 1
        if (close_r and not open_r) or (close_a and not open_a):
            close_no_open += 1
        if not (open_r or open_a or close_r or close_a):
            # crude: looks like step-by-step without tags
            if any(x in t.lower() for x in ("step", "first", "then", "=")):
                prose += 1
    return {
        "both_reasoning": both_r / n,
        "both_answer": both_a / n,
        "proper": proper / n,
        "prose": prose / n,
        "open_never_closed": open_never / n,
        "closed_without_open": close_no_open / n,
    }


def collect(root: Path) -> dict[int, dict[str, list]]:
    by_k: dict[int, dict[str, list]] = defaultdict(lambda: {"flex": [], "strict": [], "fmt": []})
    for shard in sorted(root.glob("gsm8k-k*-s*")):
        m = re.match(r"gsm8k-k(\d+)-s(\d+)$", shard.name)
        if not m:
            continue
        k, seed = int(m.group(1)), int(m.group(2))
        results = list(shard.rglob("results_*.json"))
        answers = list(shard.rglob("answers_gsm8k.json"))
        if not results:
            continue
        r = json.loads(results[0].read_text())
        metrics = (r.get("results") or {}).get("gsm8k") or {}
        flex = metrics.get("exact_match,flexible-extract")
        strict = metrics.get("exact_match,strict-match")
        if flex is None or strict is None:
            continue
        by_k[k]["flex"].append(float(flex))
        by_k[k]["strict"].append(float(strict))
        if answers:
            rows = json.loads(answers[0].read_text())
            resps = [row.get("response") or "" for row in rows]
            by_k[k]["fmt"].append(format_stats(resps))
        print(f"  k={k} seed={seed}: flex={flex:.4f} strict={strict:.4f}")
    return by_k


def write_summary(root: Path, by_k: dict[int, dict[str, list]], model: str) -> None:
    ks = sorted(by_k)
    lines = [
        "### Run — GRPO-prompt GSM8K k-shot × 3 few-shot seeds",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Model | `{model}` |",
        "| Prompt | GRPO-style system (mentions few-shot demos if any) + question; gold uses `<reasoning>`/`<answer>` |",
        f"| Shots | k = {', '.join(str(k) for k in ks)} |",
        "| Few-shot seeds | 7, 42, 1234 (mean±std over seeds; k=0 still uses seed slot for determinism) |",
        "| Decode | greedy · batch=32 · max_gen=1024 |",
        f"| Output | `{root}` |",
        "| Status | Done |",
        "",
        "**Scores (n=1319; mean±std over 3 few-shot seeds)**",
        "",
        "| k | flex | strict (`<answer>`) |",
        "| ---: | ---: | ---: |",
    ]
    for k in ks:
        lines.append(f"| {k} | {_mean_std(by_k[k]['flex'])} | {_mean_std(by_k[k]['strict'])} |")

    lines += [
        "",
        "**Trace format (% mean±std over 3 seeds, n=1319)**",
        "",
    ]
    # header
    hdr = "| Pattern | " + " | ".join(f"k={k}" for k in ks) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in ks) + " |"
    lines += [hdr, sep]

    def row(label: str, key: str) -> str:
        cells = []
        for k in ks:
            vals = [f[key] for f in by_k[k]["fmt"]] if by_k[k]["fmt"] else []
            cells.append(_mean_std_pct(vals))
        return f"| {label} | " + " | ".join(cells) + " |"

    lines += [
        row("Both `<reasoning>`…`</reasoning>`", "both_reasoning"),
        row("Both `<answer>`…`</answer>`", "both_answer"),
        row("Proper format (reasoning **and** answer tags)", "proper"),
        row("No tags, step-by-step prose", "prose"),
        row("Opened but never closed (reasoning and/or answer)", "open_never_closed"),
        row("Closed without opening (reasoning and/or answer)", "closed_without_open"),
        "",
    ]
    # best strict
    best_k, best = None, -1.0
    for k in ks:
        if by_k[k]["strict"]:
            m = statistics.mean(by_k[k]["strict"])
            if m > best:
                best, best_k = m, k
    if best_k is not None:
        lines.append(
            f"**Read:** Best mean strict ≈ **k={best_k}** ({_mean_std(by_k[best_k]['strict'])}; "
            f"flex {_mean_std(by_k[best_k]['flex'])})."
        )
        lines.append("")
    # Prefer WORKLOG only (no extra SUMMARY.md). Print block for copy/sync.
    text = "\n".join(lines) + "\n"
    print(text)
    out = root / "summary_block.txt"
    out.write_text(text)
    print(f"wrote {out} (paste into WORKLOG.md — do not add new .md files)", file=__import__("sys").stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("outputs/lm_eval/SmolLM2-360M-Instruct-reasoning-gsm8k-k1-5-3seeds"),
    )
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    args = ap.parse_args()
    print(f"scanning {args.root}")
    by_k = collect(args.root)
    write_summary(args.root, by_k, args.model)


if __name__ == "__main__":
    main()
