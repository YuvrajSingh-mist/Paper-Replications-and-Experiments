# Generate rollouts against the OpenEnv TermDraw server and score them.
"""Writes JSONL: prompt, completion/tool result, reward, task meta."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from termdraw_rl.data.prepare import load_tasks
from termdraw_rl.envs.termdraw import make_termdraw_factory
from termdraw_rl.prompts.termdraw import build_messages


def _pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fetch TermDraw OpenEnv rollouts.")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    parser.add_argument("--env-url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", default="outputs/rollouts/rollouts.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--limit", type=int, default=None, help="Max tasks (default: all 12).")
    args = parser.parse_args(argv)

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    device = _pick_device()
    print(f"device={device}  model={args.model}  env={args.env_url}")

    root = Path(__file__).resolve().parents[2]
    # Ensure OpenEnv package import path
    envs = root / "envs"
    if str(envs) not in sys.path:
        sys.path.insert(0, str(envs))

    tasks = load_tasks()
    if args.limit is not None:
        tasks = tasks[: args.limit]

    tok = AutoTokenizer.from_pretrained(args.model)
    template_path = root / "templates" / "chatml_tools.jinja"
    if template_path.is_file():
        tok.chat_template = template_path.read_text()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.to(device)
    model.eval()

    EnvCls = make_termdraw_factory(args.env_url)
    env = EnvCls()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as f:
        for t in tasks:
            messages = build_messages(t, tool_hint=True)
            obs = env.reset(
                prompt=messages,
                task_prompt=t["prompt"],
                assertions_json=json.dumps(t["assertions"]),
                task_id=t["task_id"],
                category=t["category"],
            )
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
            # Best-effort: if model emitted a bare diagram, submit it directly.
            try:
                tool_resp = env.submit(completion)
            except Exception as e:  # noqa: BLE001
                tool_resp = f"error={e}"
            row = {
                "task_id": t["task_id"],
                "category": t["category"],
                "difficulty": t["difficulty"],
                "obs": obs,
                "completion": completion,
                "tool_response": tool_resp,
                "reward": float(getattr(env, "reward", 0.0) or 0.0),
            }
            f.write(json.dumps(row) + "\n")
            print(f"{t['task_id']}  reward={row['reward']:.3f}")

    print(f"done → {out}")


if __name__ == "__main__":
    main()
