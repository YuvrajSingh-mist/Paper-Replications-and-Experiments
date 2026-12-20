"""Helper builders for GRPO/DAPO config, dynamic filtering, and final pass@k eval."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Callable

from trl import GRPOConfig

from common.helpers import load_config, resolve_path
from grpo.rewards import score_answer, score_format_reward, score_overlong_length
from grpo.workers import DynamicBatchFilter

logger = logging.getLogger("grpo.train")

DEFAULT_PLOT_ORDER = (
    "eval_rewards/*,eval_accuracy/*,eval_format/*,eval_completions/*,eval_system/*,"
    "lm_eval/*,"
    "train_rewards/*,train_accuracy/*,train_format/*,train_completions/*,"
    "train_optimization/*,train_system/*"
)


def build_grpo_config(
    cfg: dict[str, Any],
    *,
    out: Path,
    run_name: str,
    report: list[str],
    reward_weights: list[float],
    eval_strategy: str,
    has_eval_ds: bool,
    save_model: bool,
    max_steps: int | None,
) -> GRPOConfig:
    """Build a TRL ``GRPOConfig`` with GRPO/DAPO fields from YAML."""
    g = cfg["grpo"]
    resolved_max_steps = int(max_steps) if max_steps is not None else int(g.get("max_steps", -1))
    kwargs: dict[str, Any] = {
        "output_dir": str(out),
        "run_name": run_name,
        "seed": int(cfg.get("seed", 42)),
        "num_generations": int(g["num_generations"]),
        "max_completion_length": int(g["max_completion_length"]),
        "temperature": float(g.get("temperature", 0.0)),
        "top_p": float(g.get("top_p", 1.0)),
        "beta": float(g.get("beta", 0.0)),
        "loss_type": str(g.get("loss_type", "dapo")),
        "epsilon": float(g.get("epsilon", 0.2)),
        "epsilon_high": float(g["epsilon_high"]) if g.get("epsilon_high") is not None else None,
        "delta": float(g["delta"]) if g.get("delta") is not None else None,
        "mask_truncated_completions": bool(g.get("mask_truncated_completions", False)),
        "scale_rewards": str(g.get("scale_rewards", "group")),
        "importance_sampling_level": str(g.get("importance_sampling_level", "token")),
        "reward_weights": reward_weights,
        "learning_rate": float(g["learning_rate"]),
        "optim": str(g.get("optim", "adamw_torch_fused")),
        "per_device_train_batch_size": int(g["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(g.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(g["gradient_accumulation_steps"]),
        "num_train_epochs": float(g["num_train_epochs"]),
        "max_steps": resolved_max_steps,
        "gradient_checkpointing": bool(g.get("gradient_checkpointing", True)),
        "logging_steps": int(g.get("logging_steps", 1)),
        "logging_first_step": bool(g.get("logging_first_step", True)),
        "logging_strategy": str(g.get("logging_strategy", "steps")),
        "log_level": str(g.get("log_level", "info")),
        "eval_strategy": eval_strategy,
        "save_strategy": str(g.get("save_strategy", "steps")) if save_model else "no",
        "save_total_limit": int(g["save_total_limit"]) if g.get("save_total_limit") is not None and save_model else None,
        "load_best_model_at_end": bool(g.get("load_best_model_at_end", False)) and save_model and has_eval_ds,
        "metric_for_best_model": g.get("metric_for_best_model"),
        "greater_is_better": g.get("greater_is_better"),
        "bf16": bool(g.get("bf16", False)),
        "fp16": bool(g.get("fp16", False)),
        "dataloader_pin_memory": bool(g.get("dataloader_pin_memory", False)),
        "dataloader_num_workers": int(g.get("dataloader_num_workers", 0)),
        "dataloader_drop_last": bool(g.get("dataloader_drop_last", False)),
        "remove_unused_columns": bool(g.get("remove_unused_columns", False)),
        "use_vllm": False,
        "report_to": report,
        "log_completions": bool(cfg.get("log_completions", True)),
        "log_unique_prompts": bool(cfg.get("log_unique_prompts", False)),
        "num_completions_to_print": cfg.get("num_completions_to_print"),
    }
    if eval_strategy == "steps":
        kwargs["eval_steps"] = float(g.get("eval_steps", 50))
    if save_model and str(g.get("save_strategy", "steps")) == "steps":
        kwargs["save_steps"] = float(g.get("save_steps", 50))
    if g.get("num_generations_eval") is not None:
        kwargs["num_generations_eval"] = int(g["num_generations_eval"])
    return GRPOConfig(**{k: v for k, v in kwargs.items() if v is not None})


def build_dynamic_filter(
    cfg: dict[str, Any],
    train_ds: Any,
    reward_weights: list[float],
    overlong_buf: int,
) -> DynamicBatchFilter | None:
    """Create a prime-rl pre-batch zero-advantage filter when enabled."""
    g = cfg["grpo"]
    dyn_cfg = g.get("dynamic_sampling") or {}
    if not bool(dyn_cfg.get("enabled", False)):
        return None
    w_ans, w_fmt = float(reward_weights[0]), float(reward_weights[1])

    def _score(batch_inputs: list[dict[str, Any]], rollout: dict[str, Any], tok: Any) -> list[float]:
        scores: list[float] = []
        for ex, cids in zip(batch_inputs, rollout.get("completion_ids") or [], strict=True):
            text = tok.decode(cids, skip_special_tokens=True)
            ra = score_answer(text, ex["answer"])
            rf = score_format_reward(text)
            ro = score_overlong_length(len(cids)) if overlong_buf > 0 else 0.0
            scores.append(w_ans * (0.0 if ra is None else ra) + w_fmt * rf + ro)
        return scores

    logger.info("prime-rl dynamic sampling enabled: constant_batch_size=%s max_backfill_rounds=%d", dyn_cfg.get("constant_batch_size", True), int(dyn_cfg.get("max_backfill_rounds", 3)))
    return DynamicBatchFilter(
        train_dataset=train_ds, num_generations=int(g["num_generations"]), score_fn=_score,
        constant_batch_size=bool(dyn_cfg.get("constant_batch_size", True)),
        max_backfill_rounds=int(dyn_cfg.get("max_backfill_rounds", 3)),
        std_eps=float(dyn_cfg.get("std_eps", 1e-6)), seed=int(cfg.get("seed", 42)),
    )


def init_tracking_env(cfg: dict[str, Any]) -> str:
    """Set default Trackio project and plot order env vars."""
    track = cfg.get("tracking") or {}
    project = str(os.environ.get("TRACKIO_PROJECT") or track.get("project") or (cfg.get("wandb") or {}).get("project") or "mathy-grpo")
    os.environ.setdefault("TRACKIO_PROJECT", project)
    os.environ.setdefault("TRACKIO_PLOT_ORDER", DEFAULT_PLOT_ORDER)
    return project


def run_final_passk_eval(
    cfg: dict[str, Any],
    trainer: Any,
    out: Path,
    metrics: dict[str, float],
    ensure_trackio_open: Callable[[], None],
) -> None:
    """Run final full-test ``lm_eval`` pass@k and log summary metrics."""
    from eval.passk import evaluate_passk

    g = cfg["grpo"]
    eval_cfg_path = resolve_path(cfg.get("eval_config") or "configs/eval.yaml")
    pk = load_config(eval_cfg_path).get("passk") or {}
    k = int(pk.get("k", g.get("num_generations", 4)))
    summary = evaluate_passk(
        model_name_or_path=str(out / "final"), k=k,
        max_new_tokens=int(g.get("max_completion_length", pk.get("max_new_tokens", 512))),
        temperature=float(g.get("temperature", pk.get("temperature", 0.7))),
        top_p=float(g.get("top_p", pk.get("top_p", 0.95))),
        max_problems=pk.get("max_problems"), eval_config=eval_cfg_path,
        output_path=out / "lm_eval_passk",
    )
    metrics["pass@1"] = float(summary.get("pass@1") or 0.0)
    metrics["pass@k"] = float(summary.get("pass@k") or 0.0)
    metrics["pass^k"] = float(summary.get("pass^k") or 0.0)
    ensure_trackio_open()
    was_log = getattr(trainer, "log_completions", False)
    trainer.log_completions = False
    try:
        trainer.log({
            "lm_eval/pass@1": metrics["pass@1"], "lm_eval/pass@k": metrics["pass@k"],
            "lm_eval/pass^k": metrics["pass^k"], "lm_eval/correct_rate": float(summary.get("correct_rate") or 0.0),
        })
    finally:
        trainer.log_completions = was_log
    (out / "final_passk.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    logger.info("final lm-eval pass@1=%.4f pass@%d=%.4f pass^%d=%.4f", metrics["pass@1"], k, metrics["pass@k"], k, metrics["pass^k"])
