# SFT warmup on openenv/wordle-tool-calls-sft before GRPO (official Wordle recipe).
"""SFTTrainer + LoRA on solver tool-calling games; MPS-safe."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer


def _load_config(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f)


def _apply_mps_env() -> None:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")


def _tokenizer_with_tools(model_name: str, root: Path) -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.chat_template = (root / "templates" / "chatml_tools.jinja").read_text()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _flatten_reasoning(example: dict[str, Any]) -> dict[str, Any]:
    """Qwen2.5 ChatML has no reasoning_content field — fold it into content."""
    messages = []
    for msg in example["messages"]:
        m = dict(msg)
        reasoning = m.pop("reasoning_content", None)
        if reasoning:
            body = (m.get("content") or "").strip()
            m["content"] = f"{reasoning}\n{body}".strip() if body else reasoning
        # Drop null-only keys that confuse some template paths.
        for key in list(m.keys()):
            if m[key] is None:
                del m[key]
        messages.append(m)
    tools = example.get("tools")
    if isinstance(tools, str):
        tools = json.loads(tools)
    return {"messages": messages, "tools": tools}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Wordle SFT warmup (MPS).")
    parser.add_argument("--config", default="configs/sft_wordle.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    cfg = _load_config(cfg_path)

    _apply_mps_env()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device={device}  mps_available={torch.backends.mps.is_available()}")

    model_name = args.model or cfg["model_name"]
    dataset_id = args.dataset or cfg["dataset"]
    output_dir = Path(args.output_dir or cfg["output_dir"])
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    s = cfg["sft"]
    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg["dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )

    ds = load_dataset(dataset_id, split="train")
    ds = ds.map(_flatten_reasoning, remove_columns=[c for c in ds.column_names if c not in ("messages", "tools")])

    sft_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "seed": int(cfg.get("seed", 42)),
        "assistant_only_loss": bool(s.get("assistant_only_loss", True)),
        "max_length": int(s.get("max_length", 2048)),
        "num_train_epochs": float(s.get("num_train_epochs", 1)),
        "per_device_train_batch_size": int(s["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(s["gradient_accumulation_steps"]),
        "learning_rate": float(s["learning_rate"]),
        "lr_scheduler_type": s.get("lr_scheduler_type", "cosine"),
        "warmup_steps": int(s.get("warmup_steps", 5)),
        "bf16": bool(s.get("bf16", False)),
        "fp16": bool(s.get("fp16", False)),
        "activation_checkpointing": bool(s.get("activation_checkpointing", True)),
        "logging_steps": int(s.get("logging_steps", 5)),
        "save_steps": int(s.get("save_steps", 100)),
        "report_to": "none",
        "remove_unused_columns": False,
    }
    if args.max_steps is not None:
        sft_kwargs["max_steps"] = args.max_steps

    print(f"model={model_name}  dataset={dataset_id}  out={output_dir}  rows={len(ds)}")

    trainer = SFTTrainer(
        model=model_name,
        processing_class=_tokenizer_with_tools(model_name, root),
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
