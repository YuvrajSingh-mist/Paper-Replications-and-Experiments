#!/usr/bin/env python3
"""Single WORKLOG sync entrypoint (never invent scores).

  uv run python scripts/sync_worklog.py scores
  uv run python scripts/sync_worklog.py optuna --best … --max-length 512 --eval-k 0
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
from build_gsm8k_compare_table import main as compare_main  # noqa: E402

# Legible AUTO markers (k=0/1/3 score + format tables). Old H2H names still accepted.
SCORES_BEGIN = "<!-- AUTO:GSM8K_SCORES -->"
SCORES_END = "<!-- /AUTO:GSM8K_SCORES -->"
FORMAT_BEGIN = "<!-- AUTO:GSM8K_FORMAT_RATES -->"
FORMAT_END = "<!-- /AUTO:GSM8K_FORMAT_RATES -->"
# Back-compat aliases
H2H_BEGIN, H2H_END = SCORES_BEGIN, SCORES_END
FT_TAGS_BEGIN, FT_TAGS_END = FORMAT_BEGIN, FORMAT_END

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


def _discover_kshot_evals(lm_eval_root: Path) -> list[tuple[str, Path, int, str]]:
    """Find finished k-shot FT/LoRA eval dirs with answers.

    Returns (label, root, eval_k, kind) sorted by kind then k.
    kind is 'full' or 'lora'.
    """
    found: list[tuple[str, Path, int, str]] = []
    if not lm_eval_root.is_dir():
        return found
    for d in sorted(lm_eval_root.iterdir()):
        if not d.is_dir():
            continue
        m = re.match(
            r"mathy-sft-(full|lora)-k(\d+)-gsm8k-k(\d+)-3seeds$",
            d.name,
        )
        if not m:
            continue
        kind, train_k, eval_k = m.group(1), int(m.group(2)), int(m.group(3))
        if not list(d.rglob("answers_gsm8k.json")):
            continue
        label = (
            f"**full-FT k={train_k}**"
            if kind == "full"
            else f"**LoRA k={train_k}**"
        )
        if train_k != eval_k:
            label += f" (eval@{eval_k})"
        found.append((label, d, eval_k, kind))
    return found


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


def cmd_scores(args: argparse.Namespace) -> None:
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    # Fixed anchors + Round-1 @512, then any discovered k-shot FT/LoRA evals.
    # (label, root, eval_k, emphasize)
    # Final k set is 0 / 1 / 3 only (no k=5).
    final_ks = {0, 1, 3}
    plan: list[tuple[str, Path, int, bool]] = [
        ("Base Instruct", Path(MODELS[0]["root"]), 0, False),
        ("Base Instruct", Path(MODELS[0]["root"]), 1, False),
        ("Base Instruct", Path(MODELS[0]["root"]), 3, False),
        ("**SFT full-FT @512** (`final/`)", Path(MODELS[1]["root"]), 0, True),
        ("**SFT LoRA @512** (`final/`)", Path(MODELS[2]["root"]), 0, True),
    ]
    for label, root, eval_k, _kind in _discover_kshot_evals(Path("outputs/lm_eval")):
        if eval_k not in final_ks:
            continue
        plan.append((label, root, eval_k, True))
    plan += [
        ("GRPO full-FT", Path(MODELS[3]["root"]), 0, False),
        ("GRPO LoRA", Path(MODELS[4]["root"]), 0, False),
    ]
    scores_begin, scores_end = SCORES_BEGIN, SCORES_END
    format_begin, format_end = FORMAT_BEGIN, FORMAT_END
    lines = [
        scores_begin,
        "",
        "### GSM8K scores (k=0 / k=1 / k=3)",
        "",
        "| Model | k | strict mean±std | flex mean±std | proper tags % |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, root, k, emphasize in plan:
        data = collect_model(root)
        s_vals = [data.get(k, {}).get("strict", {})[s] for s in seeds if s in data.get(k, {}).get("strict", {})]
        f_vals = [data.get(k, {}).get("flex", {})[s] for s in seeds if s in data.get(k, {}).get("flex", {})]
        if not s_vals:
            lines.append(f"| {label} | {k} | — | — | — |")
            continue
        s, f = _mean_std(s_vals), _mean_std(f_vals)
        fmt = proper_tags(root, k)
        k_cell = f"**{k}**" if emphasize else str(k)
        if emphasize:
            lines.append(f"| {label} | {k_cell} | **{s}** | **{f}** | **{fmt}** |")
        else:
            lines.append(f"| {label} | {k_cell} | {s} | {f} | {fmt} |")
    lines += ["", f"_Auto-synced from verified `results_*.json` · seeds {seeds}_", "", scores_end]
    block = "\n".join(lines)

    # Format-rates table: base + every finished full fine-tune / LoRA column (k in {0,1,3}).
    tag_cols: list[tuple[str, Path, int]] = [
        ("Base k=0", Path(MODELS[0]["root"]), 0),
        ("Base k=1", Path(MODELS[0]["root"]), 1),
        ("Base k=3", Path(MODELS[0]["root"]), 3),
        ("full-FT @512 k=0", Path(MODELS[1]["root"]), 0),
        ("LoRA @512 k=0", Path(MODELS[2]["root"]), 0),
    ]
    for label, root, eval_k, kind in _discover_kshot_evals(Path("outputs/lm_eval")):
        if eval_k not in final_ks:
            continue
        short = label.replace("**", "")
        tag_cols.append((short, root, eval_k))
    tag_cols += [
        ("GRPO-full k=0", Path(MODELS[3]["root"]), 0),
        ("GRPO-LoRA k=0", Path(MODELS[4]["root"]), 0),
    ]
    col_rates = [(lab, _format_rates_by_key(root, k)) for lab, root, k in tag_cols]
    tag_lines = [
        format_begin,
        "",
        "### Response format rates (k=0 / k=1 / k=3)",
        "",
        "One column per finished evaluation that has `answers_gsm8k.json`. "
        "Round-1 full fine-tune / LoRA use **k=0**; k-shot runs use their eval-k.",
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
        format_end,
    ]
    tags_block = "\n".join(tag_lines)

    if not args.skip_compare:
        sys.argv = ["build_gsm8k_compare_table.py", "--out", str(args.compare_out)]
        compare_main()

    text = args.worklog.read_text()
    # Find existing markers (new or legacy), then rewrite with legible names.
    sb = SCORES_BEGIN if SCORES_BEGIN in text else ("<!-- AUTO:GSM8K_H2H -->" if "<!-- AUTO:GSM8K_H2H -->" in text else "")
    se = SCORES_END if SCORES_END in text else ("<!-- /AUTO:GSM8K_H2H -->" if "<!-- /AUTO:GSM8K_H2H -->" in text else "")
    if not sb or not se:
        raise SystemExit(f"missing GSM8K scores markers in {args.worklog}")
    text = re.sub(
        re.escape(sb) + r".*?" + re.escape(se),
        block.strip(),
        text,
        count=1,
        flags=re.DOTALL,
    )
    fb = FORMAT_BEGIN if FORMAT_BEGIN in text else ("<!-- AUTO:GSM8K_FT_TAGS -->" if "<!-- AUTO:GSM8K_FT_TAGS -->" in text else "")
    fe = FORMAT_END if FORMAT_END in text else ("<!-- /AUTO:GSM8K_FT_TAGS -->" if "<!-- /AUTO:GSM8K_FT_TAGS -->" in text else "")
    if fb and fe:
        text = re.sub(
            re.escape(fb) + r".*?" + re.escape(fe),
            tags_block.strip(),
            text,
            count=1,
            flags=re.DOTALL,
        )
    else:
        text = text.replace(SCORES_END, SCORES_END + "\n\n" + tags_block.strip() + "\n", 1)
    args.worklog.write_text(text)
    print(f"updated {args.worklog} GSM8K scores (k=0/1/3) + format rates + {args.compare_out}")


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
            f"### Optuna — full-FT LR @ `max_length={ml}` (train/eval k={k}) · packing",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Study | `{best.get('study_name', f'sft-gsm8k-lr-k{k}-max{ml}')}` |",
            f"| Best trial | **{best.get('best_trial')}** |",
            f"| Best `eval_loss` | **{best.get('best_value')}** |",
            f"| Best `learning_rate` | **{lr}** |",
            f"| Complete / pruned | {best.get('n_trials_complete')} / {best.get('n_trials_pruned')} |",
            f"| Next | full-FT → `outputs/sft-gsm8k-full-k{k}` · eval k={k} × 3 seeds |",
            "",
            f"_From `best.json` (Optuna subset) — full-data SFT uses this LR._",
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
    train_k = int(summary.get("train_num_fewshot") or summary.get("k") or 0)
    eval_k = int(summary.get("eval_k") or summary.get("k") or train_k)
    kind = str(summary.get("kind") or "full")
    if not ml:
        m = re.search(r"max(\d+)", f"{summary.get('eval_root', '')}{summary.get('model', '')}")
        ml = int(m.group(1)) if m else 0
    begin = f"<!-- AUTO:FT_{kind.upper()}_K{train_k}_EVAL{eval_k} -->"
    end = f"<!-- /AUTO:FT_{kind.upper()}_K{train_k}_EVAL{eval_k} -->"
    seeds = summary.get("seeds", [7, 42, 1234])
    title_kind = "LoRA" if kind == "lora" else "full-FT"
    block = "\n".join(
        [
            begin,
            "",
            f"### Final score — SFT {title_kind} train-k={train_k} · GSM8K test · **eval-k={eval_k}** × {len(seeds)} seeds",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Model | `{summary.get('model')}` |",
            f"| Test set | full GSM8K test **n={summary.get('n_test', 1319)}** |",
            f"| Train few-shot | **k={train_k}** (seed {summary.get('fewshot_seed', 7)}) |",
            f"| Eval shots | **k={eval_k}** |",
            f"| max_length | {ml or '—'} |",
            f"| Seeds | {', '.join(str(s) for s in seeds)} |",
            "| Decode | greedy · batch=32 · max_gen=1024 |",
            f"| **strict** | **{summary['strict_mean']:.4f}±{summary.get('strict_std', 0):.4f}** |",
            f"| **flex** | **{summary['flex_mean']:.4f}±{summary.get('flex_std', 0):.4f}** |",
            f"| Per-seed strict | {summary.get('strict_per_seed')} |",
            f"| Per-seed flex | {summary.get('flex_per_seed')} |",
            f"| Eval root | `{summary.get('eval_root')}` |",
            "",
            f"_Scores only — format rates are in the response-format table above._",
            "",
            end,
        ]
    )
    _upsert(args.worklog, begin, end, block, [H2H_END, FT_TAGS_END])
    print(f"updated {args.worklog} from {args.summary} (final-eval {kind} k{train_k}@eval{eval_k})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("scores", help="Sync GSM8K score + format-rate tables (k=0/1/3)")
    p.add_argument("--worklog", type=Path, default=Path("WORKLOG.md"))
    p.add_argument("--compare-out", type=Path, default=Path("outputs/lm_eval/COMPARE_GSM8K.md"))
    p.add_argument("--seeds", default="7,42,1234")
    p.add_argument("--skip-compare", action="store_true")
    p.set_defaults(func=cmd_scores)
    # Legacy alias (same as scores).
    p = sub.add_parser("h2h", help=argparse.SUPPRESS)
    p.add_argument("--worklog", type=Path, default=Path("WORKLOG.md"))
    p.add_argument("--compare-out", type=Path, default=Path("outputs/lm_eval/COMPARE_GSM8K.md"))
    p.add_argument("--seeds", default="7,42,1234")
    p.add_argument("--skip-compare", action="store_true")
    p.set_defaults(func=cmd_scores)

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
