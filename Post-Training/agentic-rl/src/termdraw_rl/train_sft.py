# SFT on TermDraw public tasks (prompt → reference.ascii).

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

from termdraw_rl.data.prepare import load_tasks, tasks_to_sft_dataset


def _load_config(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TermDraw SFT (TRL).")
    parser.add_argument("--config", default="configs/sft.yaml")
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
    output_dir = Path(args.output_dir or cfg["output_dir"])
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks(categories=cfg.get("categories"))
    ds = tasks_to_sft_dataset(tasks)
    print(f"device={device}  model={model_name}  tasks={len(tasks)}")

    s = cfg["sft"]
    lora = cfg["lora"]
    peft_config = LoraConfig(
        r=int(lora["r"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        target_modules=list(lora["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    sft_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "seed": int(cfg.get("seed", 42)),
        "num_train_epochs": float(s.get("num_train_epochs", 3)),
        "per_device_train_batch_size": int(s["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(s["gradient_accumulation_steps"]),
        "learning_rate": float(s["learning_rate"]),
        "logging_steps": int(s.get("logging_steps", 1)),
        "save_steps": int(s.get("save_steps", 50)),
        "bf16": bool(s.get("bf16", False)),
        "fp16": bool(s.get("fp16", False)),
        "activation_checkpointing": bool(s.get("activation_checkpointing", True)),
        "report_to": "none",
        "max_length": int(s.get("max_length", 2048)),
    }
    if args.max_steps is not None:
        sft_kwargs["max_steps"] = args.max_steps

    trainer = SFTTrainer(
        model=model_name,
        processing_class=tok,
        train_dataset=ds,
        peft_config=peft_config,
        args=SFTConfig(**sft_kwargs),
    )
    if device == "mps":
        trainer.model.to("mps")
    trainer.train()
    trainer.save_model(str(output_dir / "final"))
    print(f"done → {output_dir / 'final'}")


if __name__ == "__main__":
    main()
