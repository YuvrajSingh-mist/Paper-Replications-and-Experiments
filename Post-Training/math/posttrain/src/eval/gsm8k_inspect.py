"""Unified Inspect AI GSM8K evaluator (eval-k=0, question-only, zero demo variance).

Replaces lm-eval for baselines, full-FT SFT, and LoRA SFT using the exact
smollm-gsm8k eval protocol matched to training precision:
- Backend: Inspect AI `hf/` (PyTorch MPS/CUDA, no vLLM)
- Precision: `bfloat16` (LoRA merged in `float32` then cast to `bfloat16`)
- Decoding: greedy (`do_sample=False`), `max_tokens=1024`, `batch_size=32`, 1 rollout
- Grader: `math-verify` + `strict_tag` (`<answer>...</answer>`) + tag compliance stats
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

from datasets import load_dataset
from inspect_ai import Epochs, Task, eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer
from inspect_ai.solver import TaskState, generate, solver, system_message
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

from data.gsm8k import SYSTEM_PROMPT, _split_train_val_indices

_PRED_EXTRACT = [ExprExtractionConfig(), LatexExtractionConfig()]
_GOLD_EXTRACT = [ExprExtractionConfig()]
_ANSWER_SPAN_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_REASONING_TAG_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)
_EXACT_FORMAT_RE = re.compile(
    r"^\s*<reasoning>\s*.+?\s*</reasoning>\s*<answer>\s*.+?\s*</answer>\s*$",
    re.DOTALL | re.IGNORECASE,
)


def extract_gsm8k_gold(answer: str) -> str | None:
    m = re.search(r"####\s*(.+)\s*$", answer.strip())
    if not m:
        m = re.search(r"###\s*(.+)\s*$", answer.strip())
    return m.group(1).strip().replace(",", "") if m else None


def answer_span(text: str) -> str:
    m = _ANSWER_SPAN_RE.search(text)
    return m.group(1).strip() if m else text


def score_answer(pred_text: str, gold: str) -> float | None:
    gold_s = str(gold).strip()
    pred_s = answer_span(pred_text)
    try:
        gold_parsed = parse(gold_s, extraction_config=_GOLD_EXTRACT, extraction_mode="first_match")
        if not gold_parsed:
            return None
        pred_parsed = parse(pred_s, extraction_config=_PRED_EXTRACT, extraction_mode="first_match")
        if not pred_parsed:
            return 0.0
        return 1.0 if verify(gold_parsed, pred_parsed, timeout_seconds=5) else 0.0
    except Exception:
        return None


def _gsm8k_k0_samples(
    split: str = "test",
    limit: int | None = None,
    val_fraction: float = 0.1,
    val_seed: int = 42,
) -> list[Sample]:
    if split == "val":
        all_train = list(load_dataset("openai/gsm8k", "main", split="train"))
        valid = [ex for ex in all_train if extract_gsm8k_gold(ex["answer"]) is not None]
        _, val_idxs = _split_train_val_indices(len(valid), val_fraction, val_seed)
        raw = [valid[i] for i in val_idxs]
    else:
        raw = list(load_dataset("openai/gsm8k", "main", split=split))
    samples: list[Sample] = []
    for i, ex in enumerate(raw):
        gold = extract_gsm8k_gold(ex["answer"])
        if gold is None:
            continue
        samples.append(Sample(id=str(i), input=ex["question"], target=gold))
        if limit is not None and len(samples) >= limit:
            break
    return samples


def score_completions(completions: list[str], golds: list[str]) -> dict[str, float]:
    """Score (completion, gold) pairs with the exact Inspect AI math-verify + tag metrics."""
    n = len(completions)
    if n == 0:
        return {}
    mv_ok = strict_ok = exact = any_tag = unclosed = no_tags = 0
    for txt, gold in zip(completions, golds):
        val = score_answer(txt, gold)
        ok = bool(val is not None and val >= 0.5)
        has_r = bool(_REASONING_TAG_RE.search(txt))
        has_a = bool(_ANSWER_TAG_RE.search(txt))
        has_any = bool(re.search(r"</?(reasoning|answer)>", txt, re.IGNORECASE))
        if ok:
            mv_ok += 1
        if ok and has_a:
            strict_ok += 1
        if _EXACT_FORMAT_RE.match(txt):
            exact += 1
        if has_any:
            any_tag += 1
        if has_any and not (has_r and has_a):
            unclosed += 1
        if not has_any:
            no_tags += 1
    return {
        "n": float(n),
        "pass@1": round(mv_ok / n, 4),
        "strict_tag": round(strict_ok / n, 4),
        "exact_pct": round(100.0 * exact / n, 2),
        "any_tag_pct": round(100.0 * any_tag / n, 2),
        "unclosed_pct": round(100.0 * unclosed / n, 2),
        "no_tags_pct": round(100.0 * no_tags / n, 2),
    }


@scorer(metrics=[accuracy()])
def mv_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        text = state.output.completion or ""
        val = score_answer(text, target.text)
        ok = bool(val is not None and val >= 0.5)
        return Score(value=CORRECT if ok else INCORRECT, answer=text, explanation=f"gold={target.text}")
    return score


@scorer(metrics=[accuracy()])
def strict_tag_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        text = state.output.completion or ""
        val = score_answer(text, target.text)
        ok = bool(val is not None and val >= 0.5 and _ANSWER_TAG_RE.search(text))
        return Score(value=CORRECT if ok else INCORRECT, answer=text, explanation=f"gold={target.text}")
    return score


@solver
def _seeded_generate(base_seed: int):
    async def solve(state: TaskState, generate) -> TaskState:
        h = int(hashlib.sha256(str(state.sample_id).encode()).hexdigest()[:8], 16) % 1_000_000
        seed = (base_seed * 1_000_003 + h + int(state.epoch or 0)) % (2**31 - 1)
        return await generate(state, tool_calls="none", seed=seed, cache=False)
    return solve


def _extract_metrics(eval_log, k: int) -> dict[str, float | None]:
    by: dict[tuple[str, str], float] = {}
    for es in (getattr(getattr(eval_log, "results", None), "scores", None) or []):
        reducer = getattr(es, "reducer", None) or "mean"
        acc = (getattr(es, "metrics", None) or {}).get("accuracy")
        if acc is not None and getattr(acc, "value", None) is not None:
            by[(es.name, reducer)] = float(acc.value)
    out = {
        "pass@1": by.get(("mv_scorer", "pass_at_1"), by.get(("mv_scorer", "mean"))),
        "strict_tag": by.get(("strict_tag_scorer", "mean")),
    }
    if k > 1:
        out[f"pass@{k}"] = by.get(("mv_scorer", f"pass_at_{k}"))
        out[f"pass^{k}"] = by.get(("mv_scorer", f"pass_k_{k}"))
    return out


def _compute_tag_stats(eval_log) -> dict[str, float]:
    samples = getattr(eval_log, "samples", None) or []
    n = len(samples)
    if n == 0:
        return {}
    proper = exact = any_tag = unclosed = no_tags = 0
    for s in samples:
        txt = (getattr(getattr(s, "output", None), "completion", None) or "")
        has_r = bool(_REASONING_TAG_RE.search(txt))
        has_a = bool(_ANSWER_TAG_RE.search(txt))
        has_any = bool(re.search(r"</?(reasoning|answer)>", txt, re.IGNORECASE))
        if _EXACT_FORMAT_RE.match(txt):
            exact += 1
        if has_any:
            any_tag += 1
        if has_any and not (has_r and has_a):
            unclosed += 1
        if not has_any:
            no_tags += 1
    return {
        "n": n,
        "exact_pct": round(100.0 * exact / n, 2),
        "any_tag_pct": round(100.0 * any_tag / n, 2),
        "unclosed_pct": round(100.0 * unclosed / n, 2),
        "no_tags_pct": round(100.0 * no_tags / n, 2),
    }


def _merge_lora_fp32_to_bf16(adapter_repo: str, base_repo: str, dst: Path) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dst.exists():
        shutil.rmtree(dst)
    tok = AutoTokenizer.from_pretrained(base_repo)
    base = AutoModelForCausalLM.from_pretrained(base_repo, dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, adapter_repo).merge_and_unload()
    merged = merged.to(torch.bfloat16)
    merged.save_pretrained(dst)
    tok.save_pretrained(dst)
    print(f"MERGED (fp32->bf16) -> {dst}", flush=True)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--model-name", required=True, help="HF repo id or local path")
    ap.add_argument("--backend", choices=["hf", "openai"], default="hf")
    ap.add_argument("--base-model", default=None, help="Base HF repo if --is-lora")
    ap.add_argument("--is-lora", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--base-url", default=None, help="Only for --backend openai")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-connections", type=int, default=32)
    ap.add_argument("--eval-seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=1, help="k=1 greedy only; >1 also runs sampled k")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--val-seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir) / args.slug
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = _gsm8k_k0_samples(
        split=args.split,
        limit=args.limit,
        val_fraction=args.val_fraction,
        val_seed=args.val_seed,
    )

    merged_tmp: Path | None = None
    try:
        if args.backend == "hf":
            load_target = args.model_name
            if args.is_lora:
                if not args.base_model:
                    raise ValueError("--base-model required when --is-lora")
                merged_tmp = Path(f"/tmp/eval_merged_{args.slug}")
                load_target = str(_merge_lora_fp32_to_bf16(args.model_name, args.base_model, merged_tmp))
            model_str = f"hf/{load_target}" if not args.is_lora else "hf/local"
            model_args = {"dtype": args.dtype, "batch_size": args.batch_size}
            if args.is_lora:
                model_args["model_path"] = load_target
            eval_kwargs = {"model_args": model_args, "max_connections": args.batch_size}
            backend_label = f"inspect_ai_hf_{args.dtype}"
        else:
            os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
            model_str = f"openai/{args.model_name}"
            eval_kwargs = {"model_base_url": args.base_url, "max_connections": args.max_connections}
            backend_label = "inspect_ai_openai"

        summary: dict = {
            "slug": args.slug,
            "model_name": args.model_name,
            "is_lora": args.is_lora,
            "dtype": args.dtype,
            "batch_size": args.batch_size,
            "eval_k": 0,
            "split": args.split,
            "n": len(samples),
            "max_tokens": args.max_tokens,
            "eval_seed": args.eval_seed,
            "backend": backend_label,
        }

        t0 = time.time()
        p1_dir = out_dir / "inspect_pass1"
        p1_dir.mkdir(parents=True, exist_ok=True)
        task_p1 = Task(
            name=f"gsm8k_k0_pass1_{args.slug}",
            dataset=samples,
            solver=[system_message(SYSTEM_PROMPT), generate(tool_calls="none", cache=False)],
            scorer=[mv_scorer(), strict_tag_scorer()],
            epochs=Epochs(1, reducer=["mean", "pass_at_1", "pass_k_1"]),
        )
        if args.backend == "hf":
            model_args["do_sample"] = False
            logs_p1 = inspect_eval(
                task_p1,
                model=model_str,
                log_dir=str(p1_dir),
                max_tokens=args.max_tokens,
                display="none",
                cache=False,
                **eval_kwargs,
            )
        else:
            logs_p1 = inspect_eval(
                task_p1,
                model=model_str,
                log_dir=str(p1_dir),
                temperature=0.0,
                max_tokens=args.max_tokens,
                display="none",
                cache=False,
                **eval_kwargs,
            )
        if not logs_p1 or logs_p1[0].status != "success":
            raise RuntimeError(f"Greedy pass@1 failed for {args.slug}")
        summary["greedy"] = _extract_metrics(logs_p1[0], 1)
        summary["tags"] = _compute_tag_stats(logs_p1[0])
        summary["greedy_sec"] = round(time.time() - t0, 1)
        print(
            f"[{args.slug}] greedy done in {summary['greedy_sec']}s: "
            f"pass@1={summary['greedy']['pass@1']:.4f} strict={summary['greedy']['strict_tag']:.4f} "
            f"exact={summary['tags'].get('exact_pct')}%",
            flush=True,
        )

        if args.k > 1:
            t1 = time.time()
            pk_dir = out_dir / "inspect_passk"
            pk_dir.mkdir(parents=True, exist_ok=True)
            task_pk = Task(
                name=f"gsm8k_k0_pass{args.k}_{args.slug}",
                dataset=samples,
                solver=[system_message(SYSTEM_PROMPT), _seeded_generate(args.eval_seed)],
                scorer=[mv_scorer(), strict_tag_scorer()],
                epochs=Epochs(args.k, reducer=["mean", "pass_at_1", f"pass_at_{args.k}", f"pass_k_{args.k}"]),
            )
            logs_pk = inspect_eval(
                task_pk,
                model=model_str,
                log_dir=str(pk_dir),
                temperature=0.7,
                top_p=0.95,
                max_tokens=args.max_tokens,
                display="none",
                cache=False,
                **eval_kwargs,
            )
            if not logs_pk or logs_pk[0].status != "success":
                raise RuntimeError(f"Sampled k={args.k} failed for {args.slug}")
            summary[f"sampled_k{args.k}"] = _extract_metrics(logs_pk[0], args.k)
            summary[f"sampled_k{args.k}_sec"] = round(time.time() - t1, 1)

        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[{args.slug}] SAVED -> {out_dir / 'summary.json'}", flush=True)
    finally:
        if merged_tmp and merged_tmp.exists():
            shutil.rmtree(merged_tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
