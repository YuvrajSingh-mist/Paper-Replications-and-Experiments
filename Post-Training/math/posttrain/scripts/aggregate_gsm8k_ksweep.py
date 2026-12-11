#!/usr/bin/env python3
"""Aggregate GSM8K k×seed sweep: scores + tag stats → SUMMARY.md / WORKLOG patch."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKLOG = ROOT / "WORKLOG.md"

SHARD_RE = re.compile(r"^gsm8k-k(\d+)-s(\d+)$")
PROPER_RE = re.compile(
    r"<reasoning>[\s\S]*?</reasoning>\s*<answer>\s*([-+]?\d[\d,]*\.?\d*)\s*</answer>",
    re.IGNORECASE,
)
STEP_RE = re.compile(r"(step\s*\d|<<|therefore|so\s+|thus\s+|=\s*)", re.IGNORECASE)


def _mean_std(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return float("nan"), float("nan")
    if len(xs) == 1:
        return xs[0], 0.0
    return statistics.mean(xs), statistics.stdev(xs)


def tag_stats(rows: list[dict]) -> dict[str, float | int]:
    n = len(rows)
    both_reason = both_answer = proper = prose = 0
    unclosed = close_wo_open = 0
    strict_ok = flex_ok = 0
    for r in rows:
        resp = r.get("response") or ""
        m = r.get("metrics") or {}
        has_ro = "<reasoning>" in resp
        has_rc = "</reasoning>" in resp
        has_ao = "<answer>" in resp
        has_ac = "</answer>" in resp
        if has_ro and has_rc:
            both_reason += 1
        if has_ao and has_ac:
            both_answer += 1
        if PROPER_RE.search(resp):
            proper += 1
        if not has_ro and not has_ao and STEP_RE.search(resp):
            prose += 1
        # opened a tag but never closed it (reasoning and/or answer)
        if (has_ro and not has_rc) or (has_ao and not has_ac):
            unclosed += 1
        # closed a tag that was never opened
        if (has_rc and not has_ro) or (has_ac and not has_ao):
            close_wo_open += 1
        if float(m.get("exact_match:strict-match", 0) or 0) > 0:
            strict_ok += 1
        if float(m.get("exact_match:flexible-extract", 0) or 0) > 0:
            flex_ok += 1
    return {
        "n": n,
        "both_reason": both_reason,
        "both_answer": both_answer,
        "proper": proper,
        "prose": prose,
        "unclosed": unclosed,
        "close_wo_open": close_wo_open,
        "strict_correct": strict_ok,
        "flex_correct": flex_ok,
        "both_reason_pct": 100.0 * both_reason / n if n else 0.0,
        "both_answer_pct": 100.0 * both_answer / n if n else 0.0,
        "proper_pct": 100.0 * proper / n if n else 0.0,
        "prose_pct": 100.0 * prose / n if n else 0.0,
        "unclosed_pct": 100.0 * unclosed / n if n else 0.0,
        "close_wo_open_pct": 100.0 * close_wo_open / n if n else 0.0,
    }


def load_scores(results_path: Path) -> tuple[float, float]:
    data = json.loads(results_path.read_text())
    res = data.get("results", {}).get("gsm8k", data.get("results", {}))
    if "gsm8k" in data.get("results", {}):
        res = data["results"]["gsm8k"]
    flex = float(res.get("exact_match,flexible-extract", float("nan")))
    strict = float(res.get("exact_match,strict-match", float("nan")))
    return flex, strict


def find_shard_files(shard_dir: Path) -> tuple[Path | None, Path | None]:
    answers = list(shard_dir.rglob("answers_gsm8k.json"))
    results = list(shard_dir.rglob("results_*.json"))
    return (answers[0] if answers else None, results[0] if results else None)


def collect(root: Path) -> dict[int, dict[int, dict]]:
    """k -> seed -> {flex, strict, tags}."""
    out: dict[int, dict[int, dict]] = defaultdict(dict)
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        m = SHARD_RE.match(child.name)
        if not m:
            continue
        k, seed = int(m.group(1)), int(m.group(2))
        answers_p, results_p = find_shard_files(child)
        if not answers_p or not results_p:
            continue
        flex, strict = load_scores(results_p)
        rows = json.loads(answers_p.read_text())
        out[k][seed] = {"flex": flex, "strict": strict, "tags": tag_stats(rows)}
    return dict(out)


def fmt_mean_std(xs: list[float], digits: int = 4) -> str:
    mu, sd = _mean_std(xs)
    if math.isnan(mu):
        return "—"
    return f"{mu:.{digits}f}±{sd:.{digits}f}"


def fmt_pct(pcts: list[float]) -> str:
    p_mu, p_sd = _mean_std(pcts)
    if math.isnan(p_mu):
        return "—"
    return f"{p_mu:.1f}±{p_sd:.1f}%"


def build_markdown(
    data: dict[int, dict[int, dict]],
    root: Path,
    *,
    model: str,
    batch: int,
    max_gen: int,
) -> str:
    seeds = sorted({s for k in data for s in data[k]})
    ks = sorted(data)
    rel = root.relative_to(ROOT) if root.is_relative_to(ROOT) else root
    lines: list[str] = []
    lines.append("### Run — GRPO-prompt GSM8K k-shot × 3 few-shot seeds")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Model | `{model}` |")
    lines.append(
        "| Prompt | GRPO-style system (mentions few-shot demos) + question; "
        "gold uses `<reasoning>`/`<answer>` |"
    )
    lines.append(f"| Shots | k = {', '.join(map(str, ks))} |")
    lines.append(f"| Few-shot seeds | {', '.join(map(str, seeds))} (mean±std over seeds) |")
    lines.append(f"| Decode | greedy · batch={batch} · max_gen={max_gen} |")
    lines.append(f"| Output | `{rel}/` |")
    lines.append("| HF artifacts | https://huggingface.co/datasets/YuvrajSingh9886/smollm-gsm8k-lm-eval |")
    lines.append("| Status | Done |")
    lines.append("")
    lines.append("**Scores (n=1319; mean±std over 3 few-shot seeds)**")
    lines.append("")
    lines.append("| k | flex | strict (`<answer>`) |")
    lines.append("| ---: | ---: | ---: |")
    for k in ks:
        flexs = [data[k][s]["flex"] for s in sorted(data[k])]
        stricts = [data[k][s]["strict"] for s in sorted(data[k])]
        lines.append(f"| {k} | {fmt_mean_std(flexs)} | {fmt_mean_std(stricts)} |")
    lines.append("")
    lines.append("**Trace format (% mean±std over 3 seeds, n=1319)**")
    lines.append("")
    patterns = [
        ("Both `<reasoning>`…`</reasoning>`", "both_reason_pct"),
        ("Both `<answer>`…`</answer>`", "both_answer_pct"),
        ("Proper format (reasoning **and** answer tags)", "proper_pct"),
        ("No tags, step-by-step prose", "prose_pct"),
        ("Opened but never closed (reasoning and/or answer)", "unclosed_pct"),
        ("Closed without opening (reasoning and/or answer)", "close_wo_open_pct"),
    ]
    lines.append("| Pattern | " + " | ".join(f"k={k}" for k in ks) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(ks)) + " |")
    for label, pct_key in patterns:
        cells = []
        for k in ks:
            pcts = [float(data[k][s]["tags"][pct_key]) for s in sorted(data[k])]
            cells.append(fmt_pct(pcts))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")

    best_k = max(
        ks,
        key=lambda k: statistics.mean([data[k][s]["strict"] for s in data[k]]),
    )
    best_strict = fmt_mean_std([data[best_k][s]["strict"] for s in data[best_k]])
    best_flex = fmt_mean_std([data[best_k][s]["flex"] for s in data[best_k]])
    lines.append(
        f"**Read:** Best mean strict ≈ **k={best_k}** "
        f"({best_strict}; flex {best_flex})."
    )
    lines.append("")
    return "\n".join(lines)


def patch_worklog(md: str) -> None:
    text = WORKLOG.read_text()
    start = text.find("### Run — GRPO-prompt GSM8K k-shot")
    end = text.find("### Reward-format checks", start if start >= 0 else 0)
    if start < 0 or end < 0:
        raise SystemExit("WORKLOG markers not found for GSM8K k-shot section")
    new = text[:start] + md + "\n" + text[end:]
    WORKLOG.write_text(new)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root",
        type=Path,
        default=ROOT / "outputs/lm_eval/SmolLM2-360M-Instruct-reasoning-gsm8k-k1-5-3seeds",
    )
    ap.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-360M-Instruct")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-gen", type=int, default=1024)
    ap.add_argument("--write-worklog", action="store_true")
    args = ap.parse_args()
    data = collect(args.root)
    if not data:
        raise SystemExit(f"no completed shards under {args.root}")
    md = build_markdown(
        data, args.root, model=args.model, batch=args.batch, max_gen=args.max_gen
    )
    summary_path = args.root / "SUMMARY.md"
    summary_path.write_text(md + "\n")
    print(md)
    if args.write_worklog:
        patch_worklog(md)
        print(f"\n[patched] {WORKLOG}")
    print(f"[wrote] {summary_path}")


if __name__ == "__main__":
    main()
