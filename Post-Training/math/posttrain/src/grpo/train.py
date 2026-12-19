#!/usr/bin/env python3
"""TRL GRPO on GSM8K — full-model local or LoRA + vllm-metal rollouts."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback
from trl import GRPOConfig, GRPOTrainer

from common.helpers import (
    PROJECT_ROOT,
    MpsCacheCallback,
    OptunaPruningCallback,
    load_config,
    pick_torch_dtype,
    resolve_path,
    resolve_report_to,
)
from common.logging.tracking import check_logins, resolve_tracking
from data.gsm8k import build_gsm8k_grpo_dataset
from grpo.reward_weights import resolve_reward_weights
from grpo.rewards import answer_reward, configure_format_partial_weights, format_reward
from grpo.trackio_rollouts import TrackioRolloutLoggingMixin, install_grouped_trackio_callback
from grpo.workers import (
    PipelinedGRPOTrainer,
    PrefetchRolloutFunc,
    WeightSyncCallback,
    make_rollout_func,
    sync_workers,
)


class TrackioGRPOTrainer(TrackioRolloutLoggingMixin, GRPOTrainer):
    """Local-rollout GRPO with Trackio Tables/Traces for completions."""

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("grpo.train")

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "grpo.yaml"


def train_from_config(
    cfg: dict[str, Any],
    *,
    max_steps: int | None = None,
    num_train_epochs: float | None = None,
    learning_rate: float | None = None,
    output_dir: str | Path | None = None,
    run_name: str | None = None,
    report_to: list[str] | None = None,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
    eval_steps: int | None = None,
    logging_steps: int | None = None,
    tracking_extra_config: dict[str, Any] | None = None,
    save_model: bool = True,
    optuna_trial: Any | None = None,
    skip_initial_sync: bool = False,
    run_final_passk: bool | None = None,
) -> dict[str, float]:
    """Run one GRPO train (+ optional eval, pass@k, Hub) from a loaded YAML config.

    Returns:
        Scalar metrics dict (e.g. ``train_loss``, ``eval_reward``); also writes ``final_metrics.json``.
    """
    cfg = copy.deepcopy(cfg)
    out = resolve_path(output_dir or cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    track = cfg.get("tracking") or {}
    report = resolve_report_to(cfg, report_to)
    extra = tracking_extra_config or {}

    if learning_rate is not None:
        cfg.setdefault("grpo", {})["learning_rate"] = float(learning_rate)
    if num_train_epochs is not None:
        cfg.setdefault("grpo", {})["num_train_epochs"] = float(num_train_epochs)
    if max_train_samples is not None:
        cfg.setdefault("data", {})["max_train_samples"] = max_train_samples
    if max_eval_samples is not None:
        cfg.setdefault("data", {})["max_eval_samples"] = max_eval_samples
    if eval_steps is not None:
        cfg.setdefault("grpo", {})["eval_steps"] = int(eval_steps)
    if logging_steps is not None:
        cfg.setdefault("grpo", {})["logging_steps"] = int(logging_steps)

    use_peft = bool(cfg.get("use_peft", False)) or bool((cfg.get("lora") or {}).get("enabled"))
    use_remote = bool(cfg.get("use_remote_rollouts", False))
    if use_remote and not use_peft:
        raise SystemExit("use_remote_rollouts=true requires use_peft=true (LoRA adapter sync).")
    if use_peft:
        cfg.setdefault("sync", {})
        cfg["sync"]["local_adapter_dir"] = str(
            resolve_path(cfg["sync"].get("local_adapter_dir") or (out / "adapter_latest"))
        )

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = pick_torch_dtype()
    device_map = "mps" if torch.backends.mps.is_available() else "auto"
    logger.info(
        "loading %s dtype=%s device_map=%s use_peft=%s remote_rollouts=%s",
        cfg["model_name"],
        dtype,
        device_map,
        use_peft,
        use_remote,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=device_map,
    )

    peft_config = None
    if use_peft:
        init_path = cfg.get("lora_init_path")
        if init_path:
            init_p = resolve_path(init_path)
            logger.info("loading trainable LoRA from %s", init_p)
            model = PeftModel.from_pretrained(model, str(init_p), is_trainable=True)
        else:
            lora_cfg = cfg["lora"]
            peft_config = LoraConfig(
                r=int(lora_cfg["r"]),
                lora_alpha=int(lora_cfg["alpha"]),
                lora_dropout=float(lora_cfg.get("dropout", 0.0)),
                target_modules=list(lora_cfg["target_modules"]),
                task_type="CAUSAL_LM",
                bias="none",
            )

    data_cfg = cfg["data"]
    train_split = str(data_cfg.get("train_split") or data_cfg.get("split") or "train")
    train_ds = build_gsm8k_grpo_dataset(
        dataset_name=data_cfg["dataset_name"],
        subset=data_cfg.get("subset", "main"),
        split=train_split,
        max_samples=data_cfg.get("max_train_samples"),
    )
    logger.info("train examples: %d", len(train_ds))

    g = cfg["grpo"]
    resolved_run_name = str(
        run_name or track.get("run_name") or (cfg.get("wandb") or {}).get("run_name") or out.name
    )
    reward_weights, format_partial = resolve_reward_weights(g.get("reward_weights"))
    if format_partial is not None:
        configure_format_partial_weights(*format_partial)

    eval_strategy = str(g.get("eval_strategy", "no"))
    eval_ds = None
    if eval_strategy != "no":
        eval_split = str(data_cfg.get("eval_split") or "test")
        eval_ds = build_gsm8k_grpo_dataset(
            dataset_name=data_cfg["dataset_name"],
            subset=data_cfg.get("subset", "main"),
            split=eval_split,
            max_samples=data_cfg.get("max_eval_samples"),
        )
        logger.info("eval examples: %d (split=%s)", len(eval_ds), eval_split)

    resolved_max_steps = int(g.get("max_steps", -1))
    if max_steps is not None:
        resolved_max_steps = int(max_steps)

    project = str(
        os.environ.get("TRACKIO_PROJECT")
        or track.get("project")
        or (cfg.get("wandb") or {}).get("project")
        or "mathy-grpo"
    )
    os.environ.setdefault("TRACKIO_PROJECT", project)
    os.environ.setdefault(
        "TRACKIO_PLOT_ORDER",
        "eval_rewards/*,eval_accuracy/*,eval_format/*,eval_completions/*,eval_system/*,"
        "lm_eval/*,"
        "train_rewards/*,train_accuracy/*,train_format/*,train_completions/*,"
        "train_optimization/*,train_system/*",
    )

    grpo_kwargs: dict = {
        "output_dir": str(out),
        "run_name": resolved_run_name,
        "seed": int(cfg.get("seed", 42)),
        "num_generations": int(g["num_generations"]),
        "max_completion_length": int(g["max_completion_length"]),
        "temperature": float(g.get("temperature", 0.0)),
        "top_p": float(g.get("top_p", 1.0)),
        "beta": float(g.get("beta", 0.0)),
        "loss_type": str(g.get("loss_type", "grpo")),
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
        "load_best_model_at_end": bool(g.get("load_best_model_at_end", False)) and save_model and eval_ds is not None,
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
        # Keep all gens in the table (not just unique prompts) so G rollouts are visible.
        "log_unique_prompts": bool(cfg.get("log_unique_prompts", False)),
        "num_completions_to_print": cfg.get("num_completions_to_print"),
    }
    if eval_strategy == "steps":
        grpo_kwargs["eval_steps"] = float(g.get("eval_steps", 50))
    if save_model and str(g.get("save_strategy", "steps")) == "steps":
        grpo_kwargs["save_steps"] = float(g.get("save_steps", 50))
    if g.get("num_generations_eval") is not None:
        grpo_kwargs["num_generations_eval"] = int(g["num_generations_eval"])

    logger.info(
        "tracking report_to=%s project=%s run_name=%s extra=%s",
        report,
        project,
        resolved_run_name,
        list(extra.keys()),
    )
    grpo_args = GRPOConfig(**{k: v for k, v in grpo_kwargs.items() if v is not None})

    rollout_func = make_rollout_func(cfg) if use_remote else None
    use_prefetch = isinstance(rollout_func, PrefetchRolloutFunc)

    trainer_kwargs: dict = {
        "model": model,
        "reward_funcs": [answer_reward, format_reward],
        "args": grpo_args,
        "train_dataset": train_ds,
        "processing_class": tokenizer,
    }
    if eval_ds is not None:
        trainer_kwargs["eval_dataset"] = eval_ds
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config
    if rollout_func is not None:
        trainer_kwargs["rollout_func"] = rollout_func

    trainer_cls = PipelinedGRPOTrainer if use_prefetch else TrackioGRPOTrainer
    trainer = trainer_cls(**trainer_kwargs)
    # Trackio Traces for full rollouts (train + eval); tables via TRL + mixin.
    roll_cfg = cfg.get("trackio_rollouts") or {}
    trainer.trackio_traces = bool(roll_cfg.get("traces", True))
    raw_max_traces = roll_cfg.get("max_traces_per_log")
    trainer.trackio_max_traces_per_log = int(raw_max_traces) if raw_max_traces is not None else 0

    if torch.backends.mps.is_available():
        trainer.add_callback(MpsCacheCallback(every_steps=5))
    if optuna_trial is not None:
        trainer.add_callback(OptunaPruningCallback(optuna_trial, metric="eval_reward"))
    # Early stop only when we checkpoint (full runs). Optuna trials use save_model=False.
    patience_raw = g.get("early_stopping_patience")
    if patience_raw is not None and save_model and eval_ds is not None:
        trainer.add_callback(
            EarlyStoppingCallback(
                early_stopping_patience=int(patience_raw),
                early_stopping_threshold=float(g.get("early_stopping_threshold", 0.0)),
            )
        )

    if use_remote:
        if not skip_initial_sync:
            local = Path(cfg["sync"]["local_adapter_dir"])
            local.mkdir(parents=True, exist_ok=True)
            trainer.model.save_pretrained(local)
            try:
                sync_workers(local, cfg)
            except Exception:  # noqa: BLE001
                logger.exception(
                    "initial weight sync failed — start workers with --enable-lora "
                    "and VLLM_ALLOW_RUNTIME_LORA_UPDATING=1, then retry"
                )
                raise
        trainer.add_callback(
            WeightSyncCallback(
                cfg,
                trainer.model,
                prefetch=rollout_func if use_prefetch else None,
                trainer=trainer if use_prefetch else None,
            )
        )

    metrics: dict[str, float] = {}
    trackio_cbs = install_grouped_trackio_callback(trainer)

    def _ensure_trackio_open() -> None:
        for cb in trackio_cbs:
            if not getattr(cb, "_initialized", True):
                cb.setup(trainer.args, trainer.state, trainer.model)

    try:
        train_out = trainer.train()
        if train_out and getattr(train_out, "metrics", None):
            metrics.update({k: float(v) for k, v in train_out.metrics.items() if isinstance(v, (int, float))})
        if eval_ds is not None:
            _ensure_trackio_open()
            ev = trainer.evaluate()
            metrics.update({k: float(v) for k, v in ev.items() if isinstance(v, (int, float))})
        if save_model:
            trainer.save_model(str(out / "final"))
            logger.info("saved → %s", out / "final")

        do_passk = (
            run_final_passk if run_final_passk is not None else bool(cfg.get("passk_after_train", True))
        )
        if do_passk and save_model:
            from eval.passk import evaluate_passk

            eval_cfg_path = resolve_path(cfg.get("eval_config") or "configs/eval.yaml")
            pk = load_config(eval_cfg_path).get("passk") or {}
            k = int(pk.get("k", g.get("num_generations", 4)))
            summary = evaluate_passk(
                model_name_or_path=str(out / "final"),
                k=k,
                max_new_tokens=int(g.get("max_completion_length", pk.get("max_new_tokens", 512))),
                temperature=float(g.get("temperature", pk.get("temperature", 0.7))),
                top_p=float(g.get("top_p", pk.get("top_p", 0.95))),
                max_problems=pk.get("max_problems"),
                eval_config=eval_cfg_path,
                output_path=out / "lm_eval_passk",
            )
            metrics["pass@1"] = float(summary.get("pass@1") or 0.0)
            metrics["pass@k"] = float(summary.get("pass@k") or 0.0)
            metrics["pass^k"] = float(summary.get("pass^k") or 0.0)
            _ensure_trackio_open()
            was_log_comp = getattr(trainer, "log_completions", False)
            trainer.log_completions = False
            try:
                trainer.log(
                    {
                        "lm_eval/pass@1": metrics["pass@1"],
                        "lm_eval/pass@k": metrics["pass@k"],
                        "lm_eval/pass^k": metrics["pass^k"],
                        "lm_eval/correct_rate": float(summary.get("correct_rate") or 0.0),
                    }
                )
            finally:
                trainer.log_completions = was_log_comp
            (out / "final_passk.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
            logger.info(
                "final lm-eval pass@1=%.4f pass@%d=%.4f pass^%d=%.4f",
                metrics["pass@1"],
                k,
                metrics["pass@k"],
                k,
                metrics["pass^k"],
            )
    finally:
        for cb in trackio_cbs:
            if getattr(cb, "_initialized", False):
                cb.on_train_end(trainer.args, trainer.state, trainer.model)
        if use_prefetch and isinstance(rollout_func, PrefetchRolloutFunc):
            rollout_func.shutdown()

    (out / "final_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--max-steps", type=int, default=None, help="Override for smoke runs")
    parser.add_argument("--skip-initial-sync", action="store_true")
    parser.add_argument("--skip-login-check", action="store_true")
    parser.add_argument("--skip-passk", action="store_true", help="Skip final pass@k / pass^k eval")
    args = parser.parse_args()

    cfg = load_config(args.config)
    report = resolve_report_to(cfg)
    for k, v in resolve_tracking(args.config, mode="grpo").items():
        os.environ.setdefault(k, v)
    if not args.skip_login_check:
        check_logins(need_wandb="wandb" in report)

    train_from_config(
        cfg,
        max_steps=args.max_steps,
        skip_initial_sync=args.skip_initial_sync,
        run_final_passk=False if args.skip_passk else None,
    )


if __name__ == "__main__":
    main()
