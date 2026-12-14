#!/usr/bin/env python3
"""TRL SFT on GSM8K — full-model or LoRA (Mac Mini / MPS).

Tracking: Trackio (HF-native, ``report_to="trackio"``). Device placement via
Accelerate inside Trainer (no manual ``device_map`` on single-MPS Macs).
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

from common.logging import (
    JsonlMetricsCallback,
    MetricsHygieneCallback,
    setup_run_logging,
    write_run_snapshot,
)
from data.gsm8k import build_gsm8k_sft_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("sft.train")

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "sft.yaml"


class MpsCacheCallback(TrainerCallback):
    """Periodic MPS cache clear — long runs otherwise fragment and die on loss.item().

    ``empty_cache`` can surface *async* OOM from a prior step; never let that kill the run.
    """

    def __init__(self, every_steps: int = 10) -> None:
        self.every_steps = every_steps

    def on_step_end(self, args, state, control, **kwargs):  # noqa: ANN001
        if not (
            torch.backends.mps.is_available()
            and state.global_step
            and state.global_step % self.every_steps == 0
        ):
            return control
        try:
            import gc

            gc.collect()
            torch.mps.synchronize()
            torch.mps.empty_cache()
        except RuntimeError as e:
            logger.warning("mps cache clear skipped at step=%s: %s", state.global_step, e)
        return control


class OptunaPruningCallback(TrainerCallback):
    """Report ``eval_loss`` each eval; stop early if Optuna's pruner says so."""

    def __init__(self, trial: Any, metric: str = "eval_loss") -> None:
        self.trial = trial
        self.metric = metric

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):  # noqa: ANN001
        import optuna

        if not metrics or self.metric not in metrics:
            return control
        value = float(metrics[self.metric])
        self.trial.report(value, step=int(state.global_step))
        if self.trial.should_prune():
            logger.info(
                "optuna prune trial=%s step=%s %s=%.6f",
                self.trial.number,
                state.global_step,
                self.metric,
                value,
            )
            raise optuna.TrialPruned(
                f"trial {self.trial.number} pruned at step {state.global_step} "
                f"({self.metric}={value:.6f})"
            )
        return control


SMOLLM_TRAINING_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'assistant' %}"
    "{{'<|im_start|>' + message['role'] + '\\n'}}"
    "{% generation %}{{message['content'] + '<|im_end|>\\n'}}{% endgeneration %}"
    "{% else %}"
    "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n'}}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def load_config(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def _resolve_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def pick_dtype(*, bf16: bool = False) -> torch.dtype:
    if bf16 and torch.cuda.is_available():
        return torch.bfloat16
    if torch.backends.mps.is_available() or torch.cuda.is_available():
        return torch.float32
    return torch.float32


def _resolve_report_to(cfg: dict[str, Any], report_to: list[str] | None) -> list[str]:
    if report_to is not None:
        return list(report_to)
    track = cfg.get("tracking") or {}
    backend = str(track.get("backend") or "trackio").lower()
    if backend in {"none", "off", "false"}:
        return ["none"]
    reporters = [backend]
    if track.get("also_wandb") and "wandb" not in reporters:
        reporters.append("wandb")
    return reporters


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
    wandb_extra_config: dict[str, Any] | None = None,
    save_model: bool = True,
    optuna_trial: Any | None = None,
    extra_callbacks: list[TrainerCallback] | None = None,
    resume_from_checkpoint: bool | str | None = None,
) -> dict[str, float]:
    """Run one SFT job. Returns metrics (includes eval_loss when eval ran)."""
    cfg = copy.deepcopy(cfg)
    out = _resolve_path(output_dir or cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    setup_run_logging(out)

    extra = tracking_extra_config or wandb_extra_config or {}
    track = cfg.get("tracking") or {}
    wandb_cfg = cfg.get("wandb") or {}

    if learning_rate is not None:
        cfg.setdefault("train", {})["learning_rate"] = float(learning_rate)
    if num_train_epochs is not None:
        cfg.setdefault("train", {})["num_train_epochs"] = float(num_train_epochs)
    if max_train_samples is not None:
        cfg.setdefault("data", {})["max_train_samples"] = max_train_samples
    if max_eval_samples is not None:
        cfg.setdefault("data", {})["max_eval_samples"] = max_eval_samples
    if eval_steps is not None:
        cfg.setdefault("train", {})["eval_steps"] = int(eval_steps)
    if logging_steps is not None:
        cfg.setdefault("train", {})["logging_steps"] = int(logging_steps)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    t_preview = cfg.get("train") or {}
    if bool(t_preview.get("assistant_only_loss", True)):
        from trl.chat_template_utils import has_generation_markers

        if not has_generation_markers(tokenizer.chat_template or ""):
            tokenizer.chat_template = SMOLLM_TRAINING_CHAT_TEMPLATE
            logger.info("patched chat_template with {% generation %} for assistant_only_loss")

    use_bf16 = bool((cfg.get("train") or {}).get("bf16", False))
    dtype = pick_dtype(bf16=use_bf16)
    use_peft = bool((cfg.get("lora") or {}).get("enabled", False))
    logger.info(
        "loading %s dtype=%s device=accelerate-auto use_peft=%s lr=%s bf16=%s",
        cfg["model_name"],
        dtype,
        use_peft,
        cfg["train"]["learning_rate"],
        use_bf16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        dtype=dtype,
        trust_remote_code=True,
    )

    peft_config = None
    if use_peft:
        from peft import LoraConfig

        lora_cfg = cfg["lora"]
        peft_config = LoraConfig(
            r=int(lora_cfg.get("r", 16)),
            lora_alpha=int(lora_cfg.get("alpha", 32)),
            lora_dropout=float(lora_cfg.get("dropout", 0.05)),
            target_modules=list(
                lora_cfg.get(
                    "target_modules",
                    ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                )
            ),
            task_type="CAUSAL_LM",
            bias="none",
        )

    data_cfg = cfg["data"]
    num_fewshot = int(data_cfg.get("num_fewshot") or 0)
    fewshot_seed = int(data_cfg.get("fewshot_seed") or 7)
    train_ds = build_gsm8k_sft_dataset(
        dataset_name=data_cfg.get("dataset_name", "openai/gsm8k"),
        subset=data_cfg.get("subset", "main"),
        split=data_cfg.get("train_split", "train"),
        max_samples=data_cfg.get("max_train_samples"),
        num_fewshot=num_fewshot,
        fewshot_seed=fewshot_seed,
    )
    eval_ds = None
    if data_cfg.get("eval_split"):
        eval_ds = build_gsm8k_sft_dataset(
            dataset_name=data_cfg.get("dataset_name", "openai/gsm8k"),
            subset=data_cfg.get("subset", "main"),
            split=data_cfg["eval_split"],
            max_samples=data_cfg.get("max_eval_samples"),
            num_fewshot=num_fewshot,
            fewshot_seed=fewshot_seed,
            # Test targets: demos always from train (no test→test leakage).
            fewshot_pool_split=data_cfg.get("train_split", "train") if num_fewshot else None,
        )
    logger.info(
        "train=%d eval=%s num_fewshot=%d fewshot_seed=%d",
        len(train_ds),
        len(eval_ds) if eval_ds else None,
        num_fewshot,
        fewshot_seed,
    )

    t = cfg["train"]
    resolved_run_name = run_name or str(
        track.get("run_name") or wandb_cfg.get("run_name") or out.name
    )
    report = _resolve_report_to(cfg, report_to)
    resolved_max_steps = -1 if max_steps is None else int(max_steps)

    project = str(
        os.environ.get("TRACKIO_PROJECT")
        or track.get("project")
        or wandb_cfg.get("project")
        or "mathy-sft"
    )
    space_id = os.environ.get("TRACKIO_SPACE_ID") or track.get("space_id")
    if space_id is not None:
        space_id = str(space_id) or None

    hparams = {
        "model_name": cfg["model_name"],
        "learning_rate": float(t["learning_rate"]),
        "num_train_epochs": float(t["num_train_epochs"]),
        "max_steps": resolved_max_steps,
        "per_device_train_batch_size": int(t["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(t["gradient_accumulation_steps"]),
        "max_length": int(t.get("max_length", 1024)),
        "bf16": bool(t.get("bf16", False)),
        "pad_to_multiple_of": t.get("pad_to_multiple_of"),
        "assistant_only_loss": bool(t.get("assistant_only_loss", True)),
        "use_peft": use_peft,
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds) if eval_ds else 0,
        "report_to": report,
        "trackio_project": project,
        "trackio_space_id": space_id,
        "accelerate": "Trainer-managed (single MPS/CUDA)",
        **extra,
    }
    write_run_snapshot(out, {"hparams": hparams, "cfg": cfg})
    logger.info(
        "tracking report_to=%s project=%s space_id=%s run_name=%s",
        report,
        project,
        space_id,
        resolved_run_name,
    )

    if "wandb" in report:
        import wandb

        if wandb.run is None:
            init_kwargs: dict[str, Any] = {
                "project": os.environ.get("WANDB_PROJECT") or project,
                "name": resolved_run_name,
                "config": hparams,
            }
            if os.environ.get("WANDB_ENTITY") or wandb_cfg.get("entity"):
                init_kwargs["entity"] = os.environ.get("WANDB_ENTITY") or str(wandb_cfg["entity"])
            if extra.get("wandb_group"):
                init_kwargs["group"] = str(extra["wandb_group"])
            if extra.get("wandb_tags"):
                init_kwargs["tags"] = list(extra["wandb_tags"])
            wandb.init(**init_kwargs)
            logger.info("wandb run → %s", wandb.run.url if wandb.run else resolved_run_name)

    has_eval = eval_ds is not None
    eval_strategy = str(t.get("eval_strategy", "no" if not has_eval else "epoch"))
    save_strategy = str(t.get("save_strategy", "epoch" if save_model and has_eval else ("steps" if save_model else "no")))
    load_best = bool(t.get("load_best_model_at_end", False)) and save_model and has_eval
    if load_best and eval_strategy != save_strategy:
        # HF requires matching strategies when loading best at end
        save_strategy = eval_strategy
    # EarlyStoppingCallback asserts metric_for_best_model; skip entirely when save_model=False
    # (Optuna trials inherit early_stopping_patience from full SFT YAML but do not checkpoint).
    patience_raw = t.get("early_stopping_patience")
    use_early_stop = patience_raw is not None and has_eval and save_model

    sft_kwargs: dict[str, Any] = dict(
        output_dir=str(out),
        run_name=resolved_run_name,
        # Repro: model/dropout seed + DataLoader seed (same YAML `seed:` by default)
        seed=int(cfg.get("seed", 42)),
        data_seed=int(t.get("data_seed", cfg.get("seed", 42))),
        learning_rate=float(t["learning_rate"]),
        optim=str(t.get("optim", "adamw_torch_fused")),
        per_device_train_batch_size=int(t["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(t.get("per_device_eval_batch_size", t["per_device_train_batch_size"])),
        gradient_accumulation_steps=int(t["gradient_accumulation_steps"]),
        num_train_epochs=float(t["num_train_epochs"]),
        logging_strategy="steps",
        logging_steps=int(t.get("logging_steps", 5)),
        logging_first_step=bool(t.get("logging_first_step", True)),
        log_level=str(t.get("log_level", "info")),
        save_steps=int(t.get("save_steps", 200)),
        eval_strategy=eval_strategy,
        eval_steps=int(t.get("eval_steps", 200)) if has_eval and eval_strategy == "steps" else None,
        bf16=bool(t.get("bf16", False)),
        fp16=bool(t.get("fp16", False)),
        max_length=int(t.get("max_length", 1024)),
        packing=bool(t.get("packing", False)),
        pad_to_multiple_of=(
            int(t["pad_to_multiple_of"]) if t.get("pad_to_multiple_of") is not None else None
        ),
        assistant_only_loss=bool(t.get("assistant_only_loss", True)),
        gradient_checkpointing=bool(t.get("gradient_checkpointing", True)),
        dataloader_pin_memory=bool(t.get("dataloader_pin_memory", False)),
        dataloader_num_workers=int(t.get("dataloader_num_workers", 0)),
        # Enables train_runtime + train_tokens_per_second on each log (HF speed_metrics).
        include_num_input_tokens_seen=str(t.get("include_num_input_tokens_seen", "non_padding")),
        report_to=report,
        project=project,
        max_steps=resolved_max_steps,
        save_strategy=save_strategy if save_model else "no",
        save_total_limit=int(t.get("save_total_limit", 2 if load_best else 1)) if save_model else 0,
        load_best_model_at_end=load_best,
        disable_tqdm=False,
    )
    if load_best or use_early_stop:
        sft_kwargs["metric_for_best_model"] = str(t.get("metric_for_best_model", "eval_loss"))
        sft_kwargs["greater_is_better"] = bool(t.get("greater_is_better", False))
    if space_id:
        sft_kwargs["trackio_space_id"] = space_id

    sft_args = SFTConfig(**{k: v for k, v in sft_kwargs.items() if v is not None})

    trainer_kwargs: dict = {
        "model": model,
        "args": sft_args,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "processing_class": tokenizer,
    }
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config

    trainer = SFTTrainer(**trainer_kwargs)
    # Hygiene first so Trackio never sees mean_token_accuracy; adds eval tok/s + elapsed_sec.
    trainer.callback_handler.callbacks.insert(0, MetricsHygieneCallback())
    trainer.add_callback(JsonlMetricsCallback(out / "metrics.jsonl"))
    if torch.backends.mps.is_available():
        trainer.add_callback(MpsCacheCallback(every_steps=5))
    if optuna_trial is not None:
        trainer.add_callback(OptunaPruningCallback(optuna_trial, metric="eval_loss"))
    # Skip early stop when save_model=False (Optuna) — HF still requires metric_for_best_model.
    if use_early_stop:
        from transformers import EarlyStoppingCallback

        trainer.add_callback(
            EarlyStoppingCallback(
                early_stopping_patience=int(patience_raw),
                early_stopping_threshold=float(t.get("early_stopping_threshold", 0.0)),
            )
        )
    for cb in extra_callbacks or []:
        trainer.add_callback(cb)

    metrics: dict[str, float] = {}
    resume_ckpt: str | bool | None = resume_from_checkpoint
    if resume_ckpt is True:
        from transformers.trainer_utils import get_last_checkpoint

        last = get_last_checkpoint(str(out))
        if not last:
            raise FileNotFoundError(f"resume requested but no checkpoint under {out}")
        resume_ckpt = last
        logger.info("resume_from_checkpoint → %s", resume_ckpt)
    try:
        logger.info("trainer.train() start run=%s resume=%s", resolved_run_name, resume_ckpt)
        train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
        metrics = {k: float(v) for k, v in (train_result.metrics or {}).items()}
        logger.info("trainer.train() done metrics=%s", metrics)

        if eval_ds is not None:
            eval_metrics = trainer.evaluate()
            metrics.update({k: float(v) for k, v in eval_metrics.items()})
            logger.info("trainer.evaluate() metrics=%s", eval_metrics)

        (out / "final_metrics.json").write_text(
            __import__("json").dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )

        if save_model:
            final_dir = out / "final"
            trainer.save_model(str(final_dir))
            tokenizer.save_pretrained(str(final_dir))
            logger.info("done → %s", final_dir)
    finally:
        if "wandb" in report:
            import wandb

            if wandb.run is not None:
                if metrics:
                    wandb.log({f"final/{k}": v for k, v in metrics.items()})
                    wandb.run.summary.update(metrics)
                wandb.finish()
                logger.info("wandb finished for %s", resolved_run_name)
        if "trainer" in locals():
            del trainer
        if "model" in locals():
            del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint-* under output_dir (HF Trainer state)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    metrics = train_from_config(
        cfg,
        max_steps=args.max_steps,
        resume_from_checkpoint=True if args.resume else None,
    )
    logger.info("metrics=%s", metrics)


if __name__ == "__main__":
    main()
