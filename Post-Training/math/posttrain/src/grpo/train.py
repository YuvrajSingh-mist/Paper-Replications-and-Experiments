#!/usr/bin/env python3
"""TRL GRPO/DAPO trainer entry point for GSM8K."""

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
from trl import GRPOTrainer

from common.helpers import (
    PROJECT_ROOT, MpsCacheCallback, OptunaPruningCallback,
    load_config, pick_torch_dtype, resolve_path, resolve_report_to,
)
from common.logging.tracking import check_logins, resolve_tracking
from data.gsm8k import build_gsm8k_grpo_dataset
from grpo.helpers import build_dynamic_filter, build_grpo_config, init_tracking_env, run_final_passk_eval
from grpo.logging import TrackioRolloutLoggingMixin, install_grouped_trackio_callback
from grpo.reward_weights import resolve_reward_weights
from grpo.rewards import answer_reward, configure_format_partial_weights, configure_overlong_reward, format_reward, overlong_reward
from grpo.workers import AsyncWeightSyncManager, PipelinedGRPOTrainer, PrefetchRolloutFunc, WeightSyncCallback, make_rollout_func, sync_workers


class TrackioGRPOTrainer(TrackioRolloutLoggingMixin, GRPOTrainer):
    """Local-rollout GRPO trainer with Trackio logging."""


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("grpo.train")

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "grpo.yaml"


def _load_model_and_peft(cfg: dict[str, Any], use_peft: bool, use_remote: bool) -> tuple[Any, Any, LoraConfig | None]:
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = pick_torch_dtype()
    device_map = "mps" if torch.backends.mps.is_available() else "auto"
    logger.info("loading %s dtype=%s device_map=%s use_peft=%s remote_rollouts=%s", cfg["model_name"], dtype, device_map, use_peft, use_remote)
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], torch_dtype=dtype, trust_remote_code=True, device_map=device_map)
    if not use_peft:
        return model, tokenizer, None
    init_path = cfg.get("lora_init_path")
    if init_path:
        init_p = resolve_path(init_path)
        logger.info("loading trainable LoRA from %s", init_p)
        return PeftModel.from_pretrained(model, str(init_p), is_trainable=True), tokenizer, None
    lc = cfg["lora"]
    peft_cfg = LoraConfig(
        r=int(lc["r"]), lora_alpha=int(lc["alpha"]), lora_dropout=float(lc.get("dropout", 0.0)),
        target_modules=list(lc["target_modules"]), task_type="CAUSAL_LM", bias="none",
    )
    return model, tokenizer, peft_cfg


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
    """Run one GRPO/DAPO training job from a loaded YAML config."""
    cfg = copy.deepcopy(cfg)
    out = resolve_path(output_dir or cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    report = resolve_report_to(cfg, report_to)
    g, data_cfg = cfg.setdefault("grpo", {}), cfg.setdefault("data", {})

    for dst, key, val, cast in (
        (g, "learning_rate", learning_rate, float), (g, "num_train_epochs", num_train_epochs, float),
        (data_cfg, "max_train_samples", max_train_samples, lambda x: x), (data_cfg, "max_eval_samples", max_eval_samples, lambda x: x),
        (g, "eval_steps", eval_steps, int), (g, "logging_steps", logging_steps, int),
    ):
        if val is not None:
            dst[key] = cast(val)

    use_peft = bool(cfg.get("use_peft", False)) or bool((cfg.get("lora") or {}).get("enabled"))
    use_remote = bool(cfg.get("use_remote_rollouts", False))
    if use_remote and not use_peft:
        raise SystemExit("use_remote_rollouts=true requires use_peft=true (LoRA adapter sync).")
    if use_peft:
        cfg.setdefault("sync", {})["local_adapter_dir"] = str(resolve_path(cfg.get("sync", {}).get("local_adapter_dir") or (out / "adapter_latest")))

    model, tokenizer, peft_config = _load_model_and_peft(cfg, use_peft, use_remote)
    train_split = str(data_cfg.get("train_split") or data_cfg.get("split") or "train")
    train_ds = build_gsm8k_grpo_dataset(data_cfg["dataset_name"], subset=data_cfg.get("subset", "main"), split=train_split, max_samples=data_cfg.get("max_train_samples"))
    logger.info("train examples: %d", len(train_ds))

    eval_strategy = str(g.get("eval_strategy", "no"))
    eval_ds = None
    if eval_strategy != "no":
        eval_split = str(data_cfg.get("eval_split") or "test")
        eval_ds = build_gsm8k_grpo_dataset(data_cfg["dataset_name"], subset=data_cfg.get("subset", "main"), split=eval_split, max_samples=data_cfg.get("max_eval_samples"))
        logger.info("eval examples: %d (split=%s)", len(eval_ds), eval_split)

    reward_weights, format_partial = resolve_reward_weights(g.get("reward_weights"))
    if format_partial is not None:
        configure_format_partial_weights(*format_partial)
    overlong_buf = int(g.get("overlong_buffer", 0) or 0)
    configure_overlong_reward(int(g["max_completion_length"]), overlong_buf, float(g.get("overlong_penalty_factor", 1.0)))
    reward_funcs = [answer_reward, format_reward] + ([overlong_reward] if overlong_buf > 0 else [])
    if overlong_buf > 0:
        reward_weights = [*reward_weights, 1.0]

    track = cfg.get("tracking") or {}
    resolved_run_name = str(run_name or track.get("run_name") or (cfg.get("wandb") or {}).get("run_name") or out.name)
    project = init_tracking_env(cfg)
    logger.info("tracking report_to=%s project=%s run_name=%s extra=%s", report, project, resolved_run_name, list((tracking_extra_config or {}).keys()))

    grpo_args = build_grpo_config(
        cfg, out=out, run_name=resolved_run_name, report=report, reward_weights=reward_weights,
        eval_strategy=eval_strategy, has_eval_ds=eval_ds is not None, save_model=save_model, max_steps=max_steps,
    )

    async_sync = None
    if use_remote and bool((cfg.get("sync") or {}).get("async_versions", False)):
        async_sync = AsyncWeightSyncManager(cfg, keep_versions=int((cfg.get("sync") or {}).get("keep_versions", 3)))
        async_sync.set_initial_version(0)
        logger.info("async versioned sync enabled: every_steps=%s max_staleness=%s keep_versions=%d", cfg["sync"].get("every_steps"), cfg["sync"].get("max_staleness", 16), async_sync.keep_versions)

    rollout_func = make_rollout_func(cfg, async_sync=async_sync) if use_remote else None
    use_prefetch = isinstance(rollout_func, PrefetchRolloutFunc)

    trainer_kwargs: dict[str, Any] = {"model": model, "reward_funcs": reward_funcs, "args": grpo_args, "train_dataset": train_ds, "processing_class": tokenizer}
    if eval_ds is not None:
        trainer_kwargs["eval_dataset"] = eval_ds
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config
    if rollout_func is not None:
        trainer_kwargs["rollout_func"] = rollout_func

    trainer = (PipelinedGRPOTrainer if use_prefetch else TrackioGRPOTrainer)(**trainer_kwargs)
    if use_prefetch:
        trainer.dynamic_filter = build_dynamic_filter(cfg, train_ds, reward_weights, overlong_buf)

    roll_cfg = cfg.get("trackio_rollouts") or {}
    trainer.trackio_traces = bool(roll_cfg.get("traces", True))
    trainer.trackio_max_traces_per_log = int(roll_cfg["max_traces_per_log"]) if roll_cfg.get("max_traces_per_log") is not None else 0
    trainer.log_completions_every_steps = int(cfg.get("log_completions_every_steps", 1) or 1)

    if torch.backends.mps.is_available():
        trainer.add_callback(MpsCacheCallback(every_steps=5))
    if optuna_trial is not None:
        trainer.add_callback(OptunaPruningCallback(optuna_trial, metric="eval_reward"))
    if g.get("early_stopping_patience") is not None and save_model and eval_ds is not None:
        trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=int(g["early_stopping_patience"]), early_stopping_threshold=float(g.get("early_stopping_threshold", 0.0))))

    if use_remote:
        if not skip_initial_sync:
            local = Path(cfg["sync"]["local_adapter_dir"])
            local.mkdir(parents=True, exist_ok=True)
            trainer.model.save_pretrained(local)
            if async_sync is not None and (local / "adapter_config.json").is_file():
                async_sync.set_adapter_config(local / "adapter_config.json")
            sync_workers(local, cfg)
        trainer.add_callback(WeightSyncCallback(cfg, trainer.model, prefetch=rollout_func if use_prefetch else None, trainer=trainer if use_prefetch else None, async_sync=async_sync))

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
        do_passk = run_final_passk if run_final_passk is not None else bool(cfg.get("passk_after_train", True))
        if do_passk and save_model:
            run_final_passk_eval(cfg, trainer, out, metrics, _ensure_trackio_open)
    finally:
        for cb in trackio_cbs:
            if getattr(cb, "_initialized", False):
                cb.on_train_end(trainer.args, trainer.state, trainer.model)
        if use_prefetch and isinstance(rollout_func, PrefetchRolloutFunc):
            rollout_func.shutdown()
        if async_sync is not None:
            async_sync.shutdown()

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
    train_from_config(cfg, max_steps=args.max_steps, skip_initial_sync=args.skip_initial_sync, run_final_passk=False if args.skip_passk else None)


if __name__ == "__main__":
    main()
