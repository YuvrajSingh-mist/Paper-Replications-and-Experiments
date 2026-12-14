# TRL GRPO training entry (MPS). Prompt + env live under prompts/ and envs/.

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset
from huggingface_hub import get_token
from peft import AutoPeftModelForCausalLM, LoraConfig
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from agentic_rl.envs.wordle import (
    make_wordle_factory,
    reward_invalid,
    reward_partial,
    reward_win,
)
from agentic_rl.prompts.wordle import WORDLE_PROMPT


def _load_config(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f)


def _apply_mps_env() -> None:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")


def _tokenizer_with_tools(model_name: str, root: Path) -> AutoTokenizer:
    """SmolLM2 stock chat format cannot render tool_calls; load tools ChatML."""
    tok = AutoTokenizer.from_pretrained(model_name)
    template_path = root / "templates" / "chatml_tools.jinja"
    tok.chat_template = template_path.read_text()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="OpenEnv Wordle + TRL GRPO (MPS).")
    parser.add_argument("--config", default="configs/grpo_wordle.yaml")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--env-url", type=str, default=None)
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    cfg = _load_config(cfg_path)

    _apply_mps_env()
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  mps_available={torch.backends.mps.is_available()}")

    model_name = args.model or cfg["model_name"]
    model_path = Path(model_name)
    if not model_path.is_absolute() and model_path.exists():
        model_name = str(model_path.resolve())
    elif not model_path.is_absolute() and (root / model_path).exists():
        model_name = str((root / model_path).resolve())

    output_dir = Path(args.output_dir or cfg["output_dir"])
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    is_adapter = (Path(model_name) / "adapter_config.json").is_file()
    peft_config = None
    if not is_adapter:
        lora_cfg = cfg["lora"]
        peft_config = LoraConfig(
            r=int(lora_cfg["r"]),
            lora_alpha=int(lora_cfg["alpha"]),
            lora_dropout=float(lora_cfg["dropout"]),
            target_modules=list(lora_cfg["target_modules"]),
            bias="none",
            task_type="CAUSAL_LM",
        )

    env_url = args.env_url or cfg["env"]["url"]
    token = get_token()
    headers = {"Authorization": f"Bearer {token}"} if token else None

    g = cfg["grpo"]
    max_steps = args.max_steps if args.max_steps is not None else int(g.get("max_steps", 20))

    dataset = Dataset.from_dict(
        {"prompt": [[{"role": "user", "content": WORDLE_PROMPT}]] * max(max_steps * 4, 16)}
    )

    train_args = GRPOConfig(
        output_dir=str(output_dir),
        seed=int(cfg.get("seed", 42)),
        use_vllm=False,
        report_to="none",
        log_completions=bool(g.get("log_completions", True)),
        num_completions_to_print=int(g.get("num_completions_to_print", 1)),
        logging_steps=int(g.get("logging_steps", 1)),
        save_steps=int(g.get("save_steps", 50)),
        max_steps=max_steps,
        learning_rate=float(g["learning_rate"]),
        lr_scheduler_type=g.get("lr_scheduler_type", "constant"),
        num_generations=int(g["num_generations"]),
        per_device_train_batch_size=int(g["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(g["gradient_accumulation_steps"]),
        activation_checkpointing=bool(g.get("activation_checkpointing", True)),
        bf16=bool(g.get("bf16", False)),
        fp16=bool(g.get("fp16", False)),
        max_completion_length=int(g["max_completion_length"]),
        mask_truncated_completions=bool(g.get("mask_truncated_completions", True)),
        max_tool_calling_iterations=int(g.get("max_tool_calling_iterations", 12)),
        temperature=float(g.get("temperature", 0.9)),
        top_p=float(g.get("top_p", 0.95)),
        beta=float(g.get("beta", 0.0)),
        loss_type=g.get("loss_type", "grpo"),
        remove_unused_columns=False,
    )

    tok_source = model_name
    model_obj: Any = model_name
    if is_adapter:
        model_obj = AutoPeftModelForCausalLM.from_pretrained(model_name)
        tok_source = model_name

    print(
        f"model={model_name}  adapter={is_adapter}  env={env_url}  "
        f"steps={max_steps}  out={output_dir}"
    )

    trainer_kwargs: dict[str, Any] = {
        "model": model_obj,
        "processing_class": _tokenizer_with_tools(tok_source, root),
        "reward_funcs": [reward_win, reward_partial, reward_invalid],
        "train_dataset": dataset,
        "args": train_args,
        "environment_factory": make_wordle_factory(env_url, headers),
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
