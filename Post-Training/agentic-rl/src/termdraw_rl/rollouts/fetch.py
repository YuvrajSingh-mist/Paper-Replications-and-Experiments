# Generate rollouts for TermDraw tasks and score them (assertion reward).
"""Writes JSONL: prompt, completion, reward, task meta — for analysis or SFT filters."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from termdraw_rl.data.prepare import load_tasks
from termdraw_rl.envs.termdraw import TermDrawEnv
from termdraw_rl.prompts.termdraw import build_messages


def _pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fetch TermDraw rollouts.")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    parser.add_argument("--out", default="outputs/rollouts/rollouts.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--limit", type=int, default=None, help="Max tasks (default: all 12).")
    args = parser.parse_args(argv)

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    device = _pick_device()
    print(f"device={device}  model={args.model}")

    tasks = load_tasks()
    if args.limit is not None:
        tasks = tasks[: args.limit]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.to(device)
    model.eval()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = TermDrawEnv()

    with out.open("w", encoding="utf-8") as f:
        for t in tasks:
            prompt = env.reset(t)
            messages = build_messages(t)
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok(text, return_tensors="pt").to(device)
            with torch.no_grad():
                gen = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=0.95,
                    pad_token_id=tok.pad_token_id,
                )
            completion = tok.decode(gen[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            step = env.step(completion)
            row = {
                "task_id": t["task_id"],
                "category": t["category"],
                "difficulty": t["difficulty"],
                "prompt": prompt,
                "completion": completion,
                "reward": step.reward,
                "info": step.info,
            }
            f.write(json.dumps(row) + "\n")
            print(f"{t['task_id']}  reward={step.reward:.3f}")

    print(f"done → {out}")


if __name__ == "__main__":
    main()
