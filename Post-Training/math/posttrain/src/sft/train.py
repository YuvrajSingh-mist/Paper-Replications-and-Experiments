#!/usr/bin/env python3
"""TRL SFT on GSM8K — full-model or LoRA (Mac Mini / MPS).

Tracking: Trackio (HF-native, ``report_to="trackio"``). Device placement via
Accelerate inside Trainer (no manual ``device_map`` on single-MPS Macs).
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import logging
import os
from pathlib import Path
from typing import Any

# Unsloth must be imported BEFORE trl/transformers/peft on CUDA for fast kernels.
_HAS_UNSLOTH = False
if os.environ.get("MATHY_USE_UNSLOTH", "auto").lower() not in {"0", "false", "no"}:
    if importlib.util.find_spec("unsloth") is not None:
        try:
            import unsloth  # noqa: F401
            _HAS_UNSLOTH = True
        except Exception as _exc:
            logging.getLogger("sft.train").warning("unsloth import skipped: %s", _exc)

import torch
import wandb
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer
from trl.chat_template_utils import has_generation_markers

from common.helpers import (
    PROJECT_ROOT,
    MpsCacheCallback,
    OptunaPruningCallback,
    load_config,
    pick_torch_dtype,
    resolve_path,
    resolve_report_to,
)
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

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "sft.yaml"

SMOLLM_TRAINING_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'assistant' and loop.last %}"
    "{{'<|im_start|>' + message['role'] + '\\n'}}"
    "{% generation %}{{message['content'] + '<|im_end|>\\n'}}{% endgeneration %}"
    "{% else %}"
    "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n'}}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)

GEMMA_TRAINING_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{%- if messages[0]['role'] == 'system' -%}"
    "{%- if messages[0]['content'] is string -%}"
    "{%- set first_user_prefix = messages[0]['content'] + '\n\n' -%}"
    "{%- else -%}"
    "{%- set first_user_prefix = messages[0]['content'][0]['text'] + '\n\n' -%}"
    "{%- endif -%}"
    "{%- set loop_messages = messages[1:] -%}"
    "{%- else -%}"
    "{%- set first_user_prefix = '' -%}"
    "{%- set loop_messages = messages -%}"
    "{%- endif -%}"
    "{%- for message in loop_messages -%}"
    "{%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) -%}"
    "{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}"
    "{%- endif -%}"
    "{%- if message['role'] == 'assistant' and loop.last -%}"
    "{{ '<start_of_turn>model\n' }}"
    "{% generation %}"
    "{%- if message['content'] is string -%}"
    "{{ message['content'] | trim }}"
    "{%- elif message['content'] is iterable -%}"
    "{%- for item in message['content'] -%}"
    "{%- if item['type'] == 'image' -%}{{ '<start_of_image>' }}"
    "{%- elif item['type'] == 'text' -%}{{ item['text'] | trim }}{%- endif -%}"
    "{%- endfor -%}"
    "{%- else -%}"
    "{{ raise_exception('Invalid content type') }}"
    "{%- endif -%}"
    "{{ '<end_of_turn>\n' }}"
    "{% endgeneration %}"
    "{%- else -%}"
    "{%- if message['role'] == 'assistant' -%}"
    "{{ '<start_of_turn>model\n' }}"
    "{%- else -%}"
    "{{ '<start_of_turn>' + message['role'] + '\n' + (first_user_prefix if loop.first else '') }}"
    "{%- endif -%}"
    "{%- if message['content'] is string -%}"
    "{{ message['content'] | trim }}"
    "{%- elif message['content'] is iterable -%}"
    "{%- for item in message['content'] -%}"
    "{%- if item['type'] == 'image' -%}{{ '<start_of_image>' }}"
    "{%- elif item['type'] == 'text' -%}{{ item['text'] | trim }}{%- endif -%}"
    "{%- endfor -%}"
    "{%- else -%}"
    "{{ raise_exception('Invalid content type') }}"
    "{%- endif -%}"
    "{{ '<end_of_turn>\n' }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{ '<start_of_turn>model\n' }}{%- endif -%}"
)


def _patch_chat_template_for_assistant_only_loss(tokenizer: Any, model_name: str) -> None:
    """Ensure tokenizer.chat_template has {% generation %} markers using the model's OWN turn tokens."""
    tmpl = tokenizer.chat_template or ""
    if has_generation_markers(tmpl):
        return
    if "<start_of_turn>" in tmpl and "<end_of_turn>" in tmpl:
        tokenizer.chat_template = GEMMA_TRAINING_CHAT_TEMPLATE
        logger.info("patched Gemma chat_template with {%% generation %%} preserving <start_of_turn>/<end_of_turn>")
    elif "<|im_start|>" in tmpl and "<|im_end|>" in tmpl:
        tokenizer.chat_template = SMOLLM_TRAINING_CHAT_TEMPLATE
        logger.info("patched SmolLM/ChatML chat_template with {%% generation %%} preserving <|im_start|>/<|im_end|>")
    else:
        raise ValueError(
            f"Refusing to overwrite unknown chat_template for {model_name!r} with SmolLM2's template. "
            "Add a model-specific {% generation %} template or use prompt-completion format."
        )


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
    out = resolve_path(output_dir or cfg["output_dir"])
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

    t_preview = cfg.get("train") or {}
    unsloth_cfg = cfg.get("unsloth") or {}
    unsloth_setting = unsloth_cfg.get("enabled", "auto")
    if isinstance(unsloth_setting, str) and unsloth_setting.lower() == "auto":
        use_unsloth = _HAS_UNSLOTH and torch.cuda.is_available()
    else:
        use_unsloth = bool(unsloth_setting) and _HAS_UNSLOTH and torch.cuda.is_available()

    use_bf16 = bool(t_preview.get("bf16", False))
    dtype = pick_torch_dtype(bf16=use_bf16)
    use_peft = bool((cfg.get("lora") or {}).get("enabled", False))
    max_length = int(t_preview.get("max_length", 2048))

    peft_config = None
    if use_unsloth:
        from unsloth import FastLanguageModel

        logger.info(
            "loading %s via Unsloth dtype=%s max_seq_length=%d use_peft=%s load_in_4bit=%s lr=%s bf16=%s",
            cfg["model_name"],
            dtype,
            max_length,
            use_peft,
            bool(unsloth_cfg.get("load_in_4bit", False)),
            cfg["train"]["learning_rate"],
            use_bf16,
        )
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg["model_name"],
            max_seq_length=max_length,
            dtype=dtype,
            load_in_4bit=bool(unsloth_cfg.get("load_in_4bit", False)),
            full_finetuning=not use_peft,
            trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if use_peft:
            lora_cfg = cfg["lora"]
            lora_dropout = float(lora_cfg.get("dropout", 0.0))
            if lora_dropout != 0.0:
                logger.info("unsloth prefers lora_dropout=0.0 for fast kernels (configured=%s)", lora_dropout)
            model = FastLanguageModel.get_peft_model(
                model,
                r=int(lora_cfg.get("r", 16)),
                lora_alpha=int(lora_cfg.get("alpha", 128)),
                lora_dropout=lora_dropout,
                target_modules=list(
                    lora_cfg.get(
                        "target_modules",
                        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    )
                ),
                use_gradient_checkpointing="unsloth" if bool(t_preview.get("gradient_checkpointing", True)) else False,
                random_state=int(cfg.get("seed", 42)),
                bias="none",
            )
    else:
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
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
        if use_peft:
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

    if bool(t_preview.get("assistant_only_loss", True)):
        _patch_chat_template_for_assistant_only_loss(tokenizer, cfg["model_name"])

    data_cfg = cfg["data"]
    num_fewshot = int(data_cfg.get("num_fewshot") or 0)
    fewshot_seed = int(data_cfg.get("fewshot_seed") or 7)
    val_fraction = float(data_cfg.get("val_fraction") or 0.0)
    val_seed = int(data_cfg.get("val_seed") if data_cfg.get("val_seed") is not None else cfg.get("seed", 42))
    train_split = str(data_cfg.get("train_split", "train"))
    eval_split = data_cfg.get("eval_split")
    train_ds = build_gsm8k_sft_dataset(
        dataset_name=data_cfg.get("dataset_name", "openai/gsm8k"),
        subset=data_cfg.get("subset", "main"),
        split=train_split,
        max_samples=data_cfg.get("max_train_samples"),
        num_fewshot=num_fewshot,
        fewshot_seed=fewshot_seed,
        val_fraction=val_fraction,
        val_seed=val_seed,
    )
    eval_ds = None
    if eval_split:
        eval_ds = build_gsm8k_sft_dataset(
            dataset_name=data_cfg.get("dataset_name", "openai/gsm8k"),
            subset=data_cfg.get("subset", "main"),
            split=str(eval_split),
            max_samples=data_cfg.get("max_eval_samples"),
            num_fewshot=num_fewshot,
            fewshot_seed=fewshot_seed,
            # Val/test targets: demos always from train subset (no leakage).
            fewshot_pool_split=train_split if num_fewshot else None,
            val_fraction=val_fraction,
            val_seed=val_seed,
        )
    logger.info(
        "train=%d (split=%s) eval=%s (split=%s) val_fraction=%.3f val_seed=%d num_fewshot=%d fewshot_seed=%d",
        len(train_ds),
        train_split,
        len(eval_ds) if eval_ds else None,
        eval_split,
        val_fraction,
        val_seed,
        num_fewshot,
        fewshot_seed,
    )

    # Sanity guard: enforce single-turn [system, user, assistant] and verify assistant mask + EOS token.
    if len(train_ds) > 0:
        sample_msgs = train_ds[0]["messages"]
        roles = [m["role"] for m in sample_msgs]
        if roles != ["system", "user", "assistant"]:
            raise ValueError(f"Expected single-turn ['system', 'user', 'assistant'], got {roles}")
        if bool(t_preview.get("assistant_only_loss", True)):
            chk = tokenizer.apply_chat_template(
                sample_msgs, tokenize=True, return_assistant_tokens_mask=True, return_dict=True
            )
            mask = chk["assistant_masks"]
            trained_txt = tokenizer.decode([i for i, m in zip(chk["input_ids"], mask) if m == 1])
            if sum(mask) == 0:
                raise RuntimeError("assistant_masks is all zeros — refusing to train with zero loss!")
            if "<end_of_turn>" not in trained_txt and "<|im_end|>" not in trained_txt:
                raise RuntimeError(
                    f"Trained assistant completion is missing native stop token (<end_of_turn> or <|im_end|>): "
                    f"{trained_txt[-80:]!r}"
                )
            logger.info(
                "chat_template guard OK: trained_tokens=%d/%d tail=%r",
                sum(mask),
                len(mask),
                trained_txt[-40:],
            )

    t = cfg["train"]
    resolved_run_name = run_name or str(
        track.get("run_name") or wandb_cfg.get("run_name") or out.name
    )
    report = resolve_report_to(cfg, report_to)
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
        "use_unsloth": use_unsloth,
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

    resolved_eval_steps = int(t.get("eval_steps", 100)) if has_eval and eval_strategy == "steps" else None
    resolved_save_steps = int(t.get("save_steps", resolved_eval_steps or 100))
    if load_best and eval_strategy == "steps" and resolved_eval_steps is not None:
        resolved_save_steps = resolved_eval_steps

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
        save_steps=resolved_save_steps,
        eval_strategy=eval_strategy,
        eval_steps=resolved_eval_steps,
        bf16=bool(t.get("bf16", False)),
        fp16=bool(t.get("fp16", False)),
        max_length=int(t.get("max_length", 1024)),
        packing=bool(t.get("packing", False)),
        pad_to_multiple_of=(
            int(t["pad_to_multiple_of"]) if t.get("pad_to_multiple_of") is not None else None
        ),
        assistant_only_loss=bool(t.get("assistant_only_loss", True)),
        # When Unsloth wraps LoRA, it configures use_gradient_checkpointing="unsloth" itself.
        gradient_checkpointing=False if (use_unsloth and use_peft) else bool(t.get("gradient_checkpointing", True)),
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
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )

        if save_model:
            final_dir = out / "final"
            trainer.save_model(str(final_dir))
            tokenizer.save_pretrained(str(final_dir))
            logger.info("done → %s", final_dir)
    finally:
        if "wandb" in report:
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
