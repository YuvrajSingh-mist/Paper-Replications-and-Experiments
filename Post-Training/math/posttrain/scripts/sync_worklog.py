#!/usr/bin/env python3
"""Single WORKLOG sync entrypoint (never invent scores).

  uv run python scripts/sync_worklog.py h2h
  uv run python scripts/sync_worklog.py optuna --best … --max-length 2048 --eval-k 5
  uv run python scripts/sync_worklog.py final-eval --summary …
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
from build_gsm8k_compare_table import MODELS, collect_model  # noqa: E402

H2H_BEGIN = "<!-- AUTO:GSM8K_H2H -->"
H2H_END = "<!-- /AUTO:GSM8K_H2H -->"
FT_TAGS_BEGIN = "<!-- AUTO:GSM8K_FT_TAGS -->"
FT_TAGS_END = "<!-- /AUTO:GSM8K_FT_TAGS -->"

_FMT_KEYS = (
    ("both_reasoning", "Both `<reasoning>`…`</reasoning>`"),
    ("both_answer", "Both `<answer>`…`</answer>`"),
    ("proper", "Proper format (reasoning **and** answer tags)"),
    ("prose", "No tags, step-by-step prose"),
    ("open_never_closed", "Opened but never closed"),
    ("closed_without_open", "Closed without opening"),
)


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
        return f"{100.0 * xs[0]:.1f}%"
    return f"{100.0 * statistics.mean(xs):.1f}±{100.0 * statistics.stdev(xs):.1f}%"


def _load_resps(answers_path: Path) -> list[str]:
    data = json.loads(answers_path.read_text())
    resps: list[str] = []
    if not isinstance(data, list):
        return resps
    for row in data:
        if not isinstance(row, dict):
            continue
        if isinstance(row.get("response"), str):
            resps.append(row["response"])
            continue
        r = row.get("filtered_resps") or row.get("resps")
        if isinstance(r, list) and r:
            cell = r[0]
            resps.append(cell[0] if isinstance(cell, list) else str(cell))
    return resps


def _format_stats(responses: list[str]) -> dict[str, float]:
    n = max(len(responses), 1)
    both_r = both_a = proper = prose = open_never = close_no_open = 0
    for text in responses:
        t = text or ""
        has_r = bool(re.search(r"<reasoning>.*?</reasoning>", t, re.I | re.S))
        has_a = bool(re.search(r"<answer>.*?</answer>", t, re.I | re.S))
        if has_r:
            both_r += 1
        if has_a:
            both_a += 1
        if has_r and has_a:
            proper += 1
        open_r = bool(re.search(r"<reasoning>", t, re.I))
        close_r = bool(re.search(r"</reasoning>", t, re.I))
        open_a = bool(re.search(r"<answer>", t, re.I))
        close_a = bool(re.search(r"</answer>", t, re.I))
        if (open_r and not close_r) or (open_a and not close_a):
            open_never += 1
        if (close_r and not open_r) or (close_a and not open_a):
            close_no_open += 1
        if not (open_r or open_a or close_r or close_a):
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


def _format_rates_by_key(root: Path, k: int) -> dict[str, str]:
    """Mean±std % over seeds for each format pattern; empty → '—'."""
    buckets: dict[str, list[float]] = {key: [] for key, _ in _FMT_KEYS}
    for shard in sorted(root.glob(f"gsm8k-k{k}-s*")):
        hits = list(shard.rglob("answers_gsm8k.json"))
        if not hits:
            continue
        stats = _format_stats(_load_resps(hits[0]))
        for key, _ in _FMT_KEYS:
            buckets[key].append(stats[key])
    return {key: _mean_std_pct(vals) for key, vals in buckets.items()}


def _proper_from_answers(root: Path, k: int) -> str | None:
    rates = _format_rates_by_key(root, k)
    v = rates.get("proper")
    return None if v == "—" else v


def proper_tags(root: Path, k: int) -> str:
    return _proper_from_answers(root, k) or "—"


def _upsert(worklog: Path, begin: str, end: str, block: str, anchors: list[str]) -> None:
    text = worklog.read_text()
    if begin in text and end in text:
        text = re.sub(
            re.escape(begin) + r".*?" + re.escape(end),
            block.strip(),
            text,
            count=1,
            flags=re.DOTALL,
        )
    else:
        for anchor in anchors:
            if anchor in text:
                if anchor.startswith("<!--"):
                    text = text.replace(anchor, anchor + "\n\n" + block.strip() + "\n", 1)
                else:
                    idx = text.find(anchor)
                    rest = text[idx:]
                    m = re.search(r"\n### ", rest)
                    insert_at = idx + (m.start() if m else len(rest))
                    text = text[:insert_at] + "\n" + block.strip() + "\n\n" + text[insert_at:]
                break
        else:
            text += "\n\n" + block.strip() + "\n"
    worklog.write_text(text)


def cmd_h2h(args: argparse.Namespace) -> None:
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    # FT rows = k=0 only. Base keeps k=0/3/5 anchors. No FT k>0 scores.
    plan = [
        ("Base Instruct", MODELS[0], 0, False),
        ("Base Instruct", MODELS[0], 3, False),
        ("Base Instruct", MODELS[0], 5, False),
        ("**SFT full-FT @512** (`final/`)", MODELS[1], 0, True),
        ("**SFT LoRA @512** (`final/`)", MODELS[2], 0, True),
        ("GRPO full-FT", MODELS[3], 0, False),
        ("GRPO LoRA", MODELS[4], 0, False),
    ]
    lines = [
        H2H_BEGIN,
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
    lines += ["", f"_Auto-synced from verified `results_*.json` · seeds {seeds}_", "", H2H_END]
    block = "\n".join(lines)

    # Separate tag-format table for fine-tuned models (plus base anchors for compare).
    # Columns grow as new FT evals land (GRPO, k-shot FT, …).
    tag_cols = [
        ("Base k=0", MODELS[0], 0),
        ("Base k=5", MODELS[0], 5),
        ("SFT-full @512 k=0", MODELS[1], 0),
        ("LoRA @512 k=0", MODELS[2], 0),
        ("GRPO-full k=0", MODELS[3], 0),
        ("GRPO-LoRA k=0", MODELS[4], 0),
    ]
    col_rates = [(lab, _format_rates_by_key(Path(meta["root"]), k)) for lab, meta, k in tag_cols]
    tag_lines = [
        FT_TAGS_BEGIN,
        "",
        "### Trace format — fine-tuned vs base anchors (structure floor)",
        "",
        "All FT columns are **k=0** (no demos) unless noted. Base k=5 is the few-shot anchor. "
        "New FT runs (k-shot FT, GRPO, …) get a column here when their `answers_gsm8k.json` exist.",
        "",
        "| Pattern | " + " | ".join(lab for lab, _ in col_rates) + " |",
        "| --- | " + " | ".join("---:" for _ in col_rates) + " |",
    ]
    for key, pattern in _FMT_KEYS:
        cells = [rates.get(key, "—") for _, rates in col_rates]
        tag_lines.append(f"| {pattern} | " + " | ".join(cells) + " |")
    tag_lines += [
        "",
        f"_Auto-synced tag counts from `answers_gsm8k.json` · seeds {seeds}_",
        "",
        FT_TAGS_END,
    ]
    tags_block = "\n".join(tag_lines)

    if not args.skip_compare:
        sys.argv = ["build_gsm8k_compare_table.py", "--out", str(args.compare_out)]
        from build_gsm8k_compare_table import main as compare_main

        compare_main()

    text = args.worklog.read_text()
    if H2H_BEGIN not in text or H2H_END not in text:
        raise SystemExit(f"missing {H2H_BEGIN} markers in {args.worklog}")
    text = re.sub(
        re.escape(H2H_BEGIN) + r".*?" + re.escape(H2H_END),
        block.strip(),
        text,
        count=1,
        flags=re.DOTALL,
    )
    if FT_TAGS_BEGIN in text and FT_TAGS_END in text:
        text = re.sub(
            re.escape(FT_TAGS_BEGIN) + r".*?" + re.escape(FT_TAGS_END),
            tags_block.strip(),
            text,
            count=1,
            flags=re.DOTALL,
        )
    else:
        # Insert right after H2H block.
        text = text.replace(H2H_END, H2H_END + "\n\n" + tags_block.strip() + "\n", 1)
    args.worklog.write_text(text)
    print(f"updated {args.worklog} H2H + FT tags + {args.compare_out}")


def cmd_optuna(args: argparse.Namespace) -> None:
    best = json.loads(args.best.read_text())
    ml, k = args.max_length, args.eval_k
    begin, end = f"<!-- AUTO:OPTUNA_MAX{ml} -->", f"<!-- /AUTO:OPTUNA_MAX{ml} -->"
    params = best.get("best_params") or best.get("params") or {}
    lr = params.get("learning_rate")
    block = "\n".join(
        [
            begin,
            "",
            f"### Optuna — full-FT LR @ `max_length={ml}` (k={k} prompt ceiling) · mini2",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Study | `{best.get('study_name', f'sft-gsm8k-lr-bs1-bf16-sub2k-max{ml}')}` |",
            f"| Best trial | **{best.get('best_trial')}** |",
            f"| Best `eval_loss` | **{best.get('best_value')}** |",
            f"| Best `learning_rate` | **{lr}** |",
            f"| Complete / pruned | {best.get('n_trials_complete')} / {best.get('n_trials_pruned')} |",
            f"| Machine | mini2 → then full-FT `outputs/sft-gsm8k-full-max{ml}` |",
            "",
            f"_Pulled from mini2 `outputs/optuna/sft-gsm8k-lr-max{ml}/best.json`._",
            "",
            end,
        ]
    )
    _upsert(
        args.worklog,
        begin,
        end,
        block,
        ["**Train window (active):**", "**Train window (for now):**", H2H_END],
    )
    print(f"updated {args.worklog} from {args.best} (optuna max{ml})")


def cmd_final_eval(args: argparse.Namespace) -> None:
    summary = json.loads(args.summary.read_text())
    ml = int(summary.get("max_length") or 0)
    k = int(summary["k"])
    if not ml:
        m = re.search(r"max(\d+)", f"{summary.get('eval_root', '')}{summary.get('model', '')}")
        ml = int(m.group(1)) if m else 0
    begin, end = f"<!-- AUTO:MAX{ml}_K{k}_EVAL -->", f"<!-- /AUTO:MAX{ml}_K{k}_EVAL -->"
    seeds = summary.get("seeds", [7, 42, 1234])
    block = "\n".join(
        [
            begin,
            "",
            f"### Final score — SFT full-FT `max{ml}` · GSM8K test · **k={k}** × {len(seeds)} seeds",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Model | `{summary.get('model', f'outputs/sft-gsm8k-full-max{ml}/final')}` |",
            f"| Test set | full GSM8K test **n={summary.get('n_test', 1319)}** (lm_eval) |",
            f"| Shots | **k={k}** |",
            f"| Seeds | {', '.join(str(s) for s in seeds)} |",
            "| Decode | greedy · batch=32 · max_gen=1024 |",
            f"| **strict** | **{summary['strict_mean']:.4f}±{summary.get('strict_std', 0):.4f}** |",
            f"| **flex** | **{summary['flex_mean']:.4f}±{summary.get('flex_std', 0):.4f}** |",
            f"| Per-seed strict | {summary.get('strict_per_seed')} |",
            f"| Per-seed flex | {summary.get('flex_per_seed')} |",
            f"| Eval root | `{summary.get('eval_root')}` |",
            "| Machine | mini2 → synced to mini1 WORKLOG |",
            "",
            f"_Final GSM8K performance for the max{ml} full-FT run._",
            "",
            end,
        ]
    )
    _upsert(args.worklog, begin, end, block, [f"<!-- /AUTO:OPTUNA_MAX{ml} -->", H2H_END])
    print(f"updated {args.worklog} from {args.summary} (final-eval)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("h2h", help="Sync H2H AUTO block + COMPARE")
    p.add_argument("--worklog", type=Path, default=Path("WORKLOG.md"))
    p.add_argument("--compare-out", type=Path, default=Path("outputs/lm_eval/COMPARE_GSM8K.md"))
    p.add_argument("--seeds", default="7,42,1234")
    p.add_argument("--skip-compare", action="store_true")
    p.set_defaults(func=cmd_h2h)

    p = sub.add_parser("optuna", help="Upsert Optuna best block")
    p.add_argument("--best", type=Path, required=True)
    p.add_argument("--worklog", type=Path, default=Path("WORKLOG.md"))
    p.add_argument("--max-length", type=int, required=True)
    p.add_argument("--eval-k", type=int, required=True)
    p.set_defaults(func=cmd_optuna)

    p = sub.add_parser("final-eval", help="Upsert final lm_eval score block")
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--worklog", type=Path, default=Path("WORKLOG.md"))
    p.set_defaults(func=cmd_final_eval)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
