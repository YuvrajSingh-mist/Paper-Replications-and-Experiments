# Single-turn GRPO on TermDraw (TRL reward_funcs + assertion scores).

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import AutoPeftModelForCausalLM, LoraConfig
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from termdraw_rl.data.prepare import load_tasks, tasks_to_grpo_dataset
from termdraw_rl.rewards.assertions import structural_reward


def _load_config(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TermDraw GRPO (TRL).")
    parser.add_argument("--config", default="configs/grpo.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    cfg = _load_config(cfg_path)

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    model_name = args.model or cfg["model_name"]
    model_path = Path(model_name)
    if not model_path.is_absolute() and (root / model_path).exists():
        model_name = str((root / model_path).resolve())
    elif model_path.exists():
        model_name = str(model_path.resolve())

    output_dir = Path(args.output_dir or cfg["output_dir"])
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    g = cfg["grpo"]
    max_steps = args.max_steps if args.max_steps is not None else int(g.get("max_steps", 50))

    tasks = load_tasks(categories=cfg.get("categories"))
    # Repeat tasks so GRPO has enough rows for max_steps * batch shape.
    repeats = max(4, (max_steps * int(g["per_device_train_batch_size"]) // max(len(tasks), 1)) + 1)
    ds = tasks_to_grpo_dataset(tasks, repeats=repeats)
    print(f"device={device}  model={model_name}  tasks={len(tasks)}  rows={len(ds)}")

    is_adapter = (Path(model_name) / "adapter_config.json").is_file()
    peft_config = None
    model_obj: Any = model_name
    if is_adapter:
        model_obj = AutoPeftModelForCausalLM.from_pretrained(model_name)
    else:
        lora = cfg["lora"]
        peft_config = LoraConfig(
            r=int(lora["r"]),
            lora_alpha=int(lora["alpha"]),
            lora_dropout=float(lora["dropout"]),
            target_modules=list(lora["target_modules"]),
            bias="none",
            task_type="CAUSAL_LM",
        )

    tok = AutoTokenizer.from_pretrained(model_name if not is_adapter else model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_args = GRPOConfig(
        output_dir=str(output_dir),
        seed=int(cfg.get("seed", 42)),
        use_vllm=False,
        report_to="none",
        logging_steps=int(g.get("logging_steps", 1)),
        save_steps=int(g.get("save_steps", 25)),
        max_steps=max_steps,
        learning_rate=float(g["learning_rate"]),
        num_generations=int(g["num_generations"]),
        per_device_train_batch_size=int(g["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(g["gradient_accumulation_steps"]),
        max_completion_length=int(g["max_completion_length"]),
        temperature=float(g.get("temperature", 0.9)),
        top_p=float(g.get("top_p", 0.95)),
        beta=float(g.get("beta", 0.0)),
        loss_type=g.get("loss_type", "grpo"),
        bf16=bool(g.get("bf16", False)),
        fp16=bool(g.get("fp16", False)),
        activation_checkpointing=bool(g.get("activation_checkpointing", True)),
        log_completions=bool(g.get("log_completions", True)),
        num_completions_to_print=int(g.get("num_completions_to_print", 1)),
        remove_unused_columns=False,
    )

    trainer_kwargs: dict[str, Any] = {
        "model": model_obj,
        "processing_class": tok,
        "reward_funcs": structural_reward,
        "train_dataset": ds,
        "args": train_args,
    }
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config

    trainer = GRPOTrainer(**trainer_kwargs)
    if device == "mps":
        trainer.model.to("mps")
    trainer.train()
    trainer.save_model(str(output_dir / "final"))
    print(f"done → {output_dir / 'final'}")


if __name__ == "__main__":
    main()
