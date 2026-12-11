#!/usr/bin/env python3
"""TRL GRPO on GSM8K — full-model local or LoRA + vllm-metal rollouts."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from data.gsm8k import build_gsm8k_grpo_dataset
from grpo.rewards import answer_reward, format_reward
from grpo.workers import WeightSyncCallback, make_rollout_func, sync_workers

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("grpo.train")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "grpo.yaml"


def load_config(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def _resolve_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def pick_dtype() -> torch.dtype:
    if torch.backends.mps.is_available():
        return torch.float32  # safest on MPS for training
    if torch.cuda.is_available():
        return torch.bfloat16
    return torch.float32


def ensure_logins(wandb_cfg: dict) -> None:
    """HF + WandB auth. Forces wandb.ai unless config overrides base_url."""
    base_url = str(wandb_cfg.get("base_url") or "https://api.wandb.ai")
    os.environ.setdefault("WANDB_BASE_URL", base_url)
    os.environ.setdefault("WANDB_PROJECT", str(wandb_cfg.get("project") or "smollm-gsm8k-grpo"))
    if wandb_cfg.get("entity"):
        os.environ.setdefault("WANDB_ENTITY", str(wandb_cfg["entity"]))

    try:
        from huggingface_hub import whoami

        info = whoami()
        logger.info("HF login ok — user=%s", info.get("name") or info.get("fullname"))
    except Exception as e:  # noqa: BLE001
        logger.warning("HF not logged in (%s). Set HF_TOKEN or run `hf auth login`.", e)

    import wandb

    ok = wandb.login(host=base_url, prompt=False)
    if not ok:
        raise SystemExit(
            f"WandB not logged in for {base_url}. Run:\n"
            f"  WANDB_BASE_URL={base_url} wandb login"
        )
    logger.info("WandB login ok — host=%s project=%s", base_url, os.environ["WANDB_PROJECT"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--max-steps", type=int, default=None, help="Override for smoke runs")
    parser.add_argument("--skip-initial-sync", action="store_true")
    parser.add_argument("--skip-login-check", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = _resolve_path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    wandb_cfg = cfg.get("wandb") or {}
    if not args.skip_login_check:
        ensure_logins(wandb_cfg)

    use_peft = bool(cfg.get("use_peft", False))
    use_remote = bool(cfg.get("use_remote_rollouts", False))
    if use_remote and not use_peft:
        raise SystemExit("use_remote_rollouts=true requires use_peft=true (LoRA adapter sync).")
    if use_peft:
        cfg["sync"]["local_adapter_dir"] = str(_resolve_path(cfg["sync"]["local_adapter_dir"]))

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = pick_dtype()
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
        from peft import LoraConfig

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
    train_ds = build_gsm8k_grpo_dataset(
        dataset_name=data_cfg["dataset_name"],
        subset=data_cfg.get("subset", "main"),
        split=data_cfg.get("split", "train"),
        max_samples=data_cfg.get("max_train_samples"),
    )
    logger.info("train examples: %d", len(train_ds))

    g = cfg["grpo"]
    run_name = str(wandb_cfg.get("run_name") or out.name)
    reward_weights = g.get("reward_weights")
    if reward_weights is not None:
        reward_weights = [float(x) for x in reward_weights]

    grpo_args = GRPOConfig(
        output_dir=str(out),
        run_name=run_name,
        seed=int(cfg.get("seed", 42)),
        learning_rate=float(g["learning_rate"]),
        per_device_train_batch_size=int(g["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(g["gradient_accumulation_steps"]),
        num_train_epochs=float(g["num_train_epochs"]),
        logging_steps=int(g.get("logging_steps", 1)),
        save_steps=int(g.get("save_steps", 100)),
        bf16=bool(g.get("bf16", False)),
        fp16=bool(g.get("fp16", False)),
        num_generations=int(g["num_generations"]),
        max_completion_length=int(g["max_completion_length"]),
        temperature=float(g.get("temperature", 0.7)),
        top_p=float(g.get("top_p", 0.95)),
        beta=float(g.get("beta", 0.0)),
        loss_type=str(g.get("loss_type", "grpo")),
        reward_weights=reward_weights,
        use_vllm=False,
        report_to=["wandb"],
        log_completions=bool(cfg.get("log_completions", True)),
        remove_unused_columns=False,  # keep `answer` for answer_reward
        max_steps=int(args.max_steps) if args.max_steps is not None else -1,
    )

    trainer_kwargs: dict = {
        "model": model,
        "reward_funcs": [answer_reward, format_reward],
        "args": grpo_args,
        "train_dataset": train_ds,
        "processing_class": tokenizer,
    }
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config
    if use_remote:
        trainer_kwargs["rollout_func"] = make_rollout_func(cfg)

    trainer = GRPOTrainer(**trainer_kwargs)

    if use_remote:
        if not args.skip_initial_sync:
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
        trainer.add_callback(WeightSyncCallback(cfg, trainer.model))

    trainer.train()
    trainer.save_model(str(out / "final"))
    logger.info("done → %s", out / "final")


if __name__ == "__main__":
    main()
