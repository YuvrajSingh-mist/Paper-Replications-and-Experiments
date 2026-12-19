#!/usr/bin/env python3
"""GSM8K pass@k / pass^k via lm-eval (task ``gsm8k_passk`` + math-verify).

Reads sampling knobs from ``configs/eval.yaml`` → ``passk:``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import nltk
import torch
import yaml
from lm_eval import simple_evaluate
from lm_eval.loggers import EvaluationTracker
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

from common.helpers import PROJECT_ROOT, load_config, resolve_path
from eval.run import pick_device, pick_dtype, resolve_model_name
from eval.tasks.gsm8k_passk import pass_at_k, pass_hat_k  # noqa: F401 — re-export

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("eval.passk")

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "eval.yaml"
CUSTOM_TASKS_DIR = Path(__file__).resolve().parent / "tasks"
GSM8K_SYSTEM_PROMPT = (
    "You are an assistant expert at solving math problems. "
    "Preceding user/assistant turns (if any) are few-shot examples — match their "
    "format and style. Think step by step inside <reasoning>...</reasoning>, then put "
    "the final numeric answer inside <answer>...</answer>."
)


def _patch_task_repeats(
    task_yaml: Path,
    *,
    task_name: str,
    k: int,
    temperature: float,
    top_p: float,
    max_gen_toks: int,
) -> Path:
    """Write a temp task YAML with repeats/k/sampling matching eval.yaml passk knobs."""
    # Strip !function so safe_load works, then re-attach.
    lines = [ln for ln in task_yaml.read_text().splitlines() if not ln.startswith("process_results:")]
    raw = yaml.safe_load("\n".join(lines)) or {}
    raw["task"] = task_name
    raw["repeats"] = int(k)
    raw["num_fewshot"] = int(raw.get("num_fewshot") or 0)
    gkw = dict(raw.get("generation_kwargs") or {})
    gkw.update(
        {
            "do_sample": True,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_gen_toks": int(max_gen_toks),
        }
    )
    raw["generation_kwargs"] = gkw
    raw["filter_list"] = [
        {"name": "passk", "filter": [{"function": "take_first_k", "k": int(k)}]},
    ]
    out = task_yaml.parent / f"_gsm8k_passk_k{k}_runtime.yaml"
    body = yaml.safe_dump(raw, sort_keys=False)
    out.write_text("process_results: !function gsm8k_passk.process_results\n" + body)
    return out


def run_passk_lm_eval(
    *,
    model: str,
    eval_cfg: dict[str, Any],
    output_path: Path,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run lm-eval task ``gsm8k_passk`` and return summary metrics."""
    pk = eval_cfg.get("passk") or {}
    k = int(pk.get("k", 4))
    temperature = float(pk.get("temperature", 0.7))
    top_p = float(pk.get("top_p", 0.95))
    max_gen_toks = int(pk.get("max_new_tokens") or eval_cfg.get("max_gen_toks") or 512)
    if limit is None and pk.get("max_problems") is not None:
        limit = int(pk["max_problems"])

    task_name = f"gsm8k_passk_k{k}"
    base_task = CUSTOM_TASKS_DIR / "gsm8k_passk.yaml"
    runtime_yaml = _patch_task_repeats(
        base_task,
        task_name=task_name,
        k=k,
        temperature=temperature,
        top_p=top_p,
        max_gen_toks=max_gen_toks,
    )
    try:
        device = eval_cfg.get("device") or pick_device()
        dtype = eval_cfg.get("dtype") or pick_dtype()
        batch_size = eval_cfg.get("batch_size", 8)
        model_name, peft_path = resolve_model_name(model)
        model_args = f"pretrained={model_name},dtype={dtype},trust_remote_code=True"
        if peft_path:
            model_args += f",peft={peft_path}"

        try:
            for pkg in ("punkt", "punkt_tab"):
                try:
                    nltk.data.find(f"tokenizers/{pkg}")
                except LookupError:
                    nltk.download(pkg, quiet=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("nltk optional: %s", exc)

        _hflm_init = HFLM.__init__

        def _hflm_init_cap(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            _hflm_init(self, *args, **kwargs)
            gc = getattr(self.model, "generation_config", None)
            if gc is not None and getattr(gc, "max_new_tokens", None) is not None:
                gc.max_new_tokens = None

        HFLM.__init__ = _hflm_init_cap  # type: ignore[method-assign]

        output_path.mkdir(parents=True, exist_ok=True)
        tracker = EvaluationTracker(output_path=str(output_path))
        task_manager = TaskManager(include_path=str(CUSTOM_TASKS_DIR))
        gen_kwargs = (
            f"max_gen_toks={max_gen_toks},do_sample=True,"
            f"temperature={temperature},top_p={top_p}"
        )
        logger.info(
            "lm-eval passk model=%s task=%s k=%d temp=%s top_p=%s limit=%s",
            model_args,
            task_name,
            k,
            temperature,
            top_p,
            limit,
        )
        results = simple_evaluate(
            model="hf",
            model_args=model_args,
            tasks=[task_name],
            device=device,
            batch_size=int(batch_size) if batch_size is not None else "auto",
            limit=limit,
            apply_chat_template=bool(eval_cfg.get("apply_chat_template", True)),
            fewshot_as_multiturn=bool(eval_cfg.get("apply_chat_template", True)),
            system_instruction=GSM8K_SYSTEM_PROMPT,
            gen_kwargs=gen_kwargs,
            log_samples=bool(eval_cfg.get("log_samples", False) or pk.get("log_samples", False)),
            evaluation_tracker=tracker,
            task_manager=task_manager,
            confirm_run_unsafe_code=True,
            num_fewshot=int(pk.get("num_fewshot", 0)),
        )
    finally:
        runtime_yaml.unlink(missing_ok=True)

    # Pull metrics (filter key is "passk")
    task_results = (results or {}).get("results") or {}
    # keys look like "gsm8k_passk_k4" with metrics "pass@k,passk" etc.
    metrics: dict[str, float] = {}
    for tname, tmetrics in task_results.items():
        if not isinstance(tmetrics, dict):
            continue
        for key, val in tmetrics.items():
            if not isinstance(val, (int, float)):
                continue
            # strip filter suffix ",passk"
            short = key.split(",")[0]
            if short in {"pass@1", "pass@k", "pass^k", "correct_rate"}:
                metrics[short] = float(val)
        metrics["task"] = tname  # type: ignore[assignment]

    return {
        "backend": "lm-eval",
        "task": task_name,
        "model": model,
        "k": k,
        "temperature": temperature,
        "top_p": top_p,
        "max_gen_toks": max_gen_toks,
        "limit": limit,
        "pass@1": metrics.get("pass@1"),
        "pass@k": metrics.get("pass@k"),
        "pass^k": metrics.get("pass^k"),
        "correct_rate": metrics.get("correct_rate"),
        "lm_eval_results": task_results,
        "device": device,
        "dtype": dtype,
        "torch_ok": bool(torch.backends.mps.is_available() or torch.cuda.is_available()),
    }


def evaluate_passk(
    *,
    model_name_or_path: str,
    dataset=None,  # kept for call-site compat; lm-eval loads GSM8K itself
    k: int = 4,
    n_samples: int | None = None,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_problems: int | None = None,
    seed: int = 42,
    eval_config: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compatibility wrapper used by ``grpo.train`` after-train hook."""
    _ = dataset, n_samples, seed
    cfg_path = resolve_path(eval_config) if eval_config else DEFAULT_CONFIG
    eval_cfg = load_config(cfg_path)
    eval_cfg.setdefault("passk", {})
    eval_cfg["passk"].update(
        {
            "k": k,
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
            "max_problems": max_problems,
        }
    )
    out = resolve_path(output_path) if output_path else resolve_path(
        (eval_cfg.get("passk") or {}).get("output_path") or eval_cfg.get("output_path") or "outputs/lm_eval/passk"
    )
    return run_passk_lm_eval(
        model=model_name_or_path,
        eval_cfg=eval_cfg,
        output_path=out,
        limit=max_problems,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--max-problems", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    pk = dict(cfg.get("passk") or {})
    if args.k is not None:
        pk["k"] = args.k
    if args.temperature is not None:
        pk["temperature"] = args.temperature
    if args.top_p is not None:
        pk["top_p"] = args.top_p
    if args.max_new_tokens is not None:
        pk["max_new_tokens"] = args.max_new_tokens
    if args.max_problems is not None:
        pk["max_problems"] = args.max_problems
    cfg["passk"] = pk

    model = args.model or str(cfg.get("model") or "HuggingFaceTB/SmolLM2-360M-Instruct")
    out = resolve_path(args.out) if args.out else resolve_path(pk.get("output_path") or "outputs/lm_eval/passk")
    summary = run_passk_lm_eval(model=model, eval_cfg=cfg, output_path=out, limit=pk.get("max_problems"))
    summary_path = out / "passk_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    logger.info(
        "lm-eval pass@1=%.4f  pass@%s=%.4f  pass^%s=%.4f  → %s",
        float(summary.get("pass@1") or 0.0),
        pk.get("k", 4),
        float(summary.get("pass@k") or 0.0),
        pk.get("k", 4),
        float(summary.get("pass^k") or 0.0),
        summary_path,
    )


if __name__ == "__main__":
    # Avoid MPS watermark surprises when launched directly
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    main()
