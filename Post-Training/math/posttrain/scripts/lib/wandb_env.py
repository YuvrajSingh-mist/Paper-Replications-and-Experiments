#!/usr/bin/env python3
"""Emit dotenv lines for WandB from a train/sweep yaml. Used by shell scripts (no eval)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text()) or {}


def resolve_wandb(config_path: Path, *, mode: str) -> dict[str, str]:
    cfg = _load(config_path)
    out: dict[str, str] = {
        "WANDB_BASE_URL": "https://api.wandb.ai",
        "WANDB_PROJECT": "smollm-gsm8k-sft",
    }

    if mode == "optuna":
        trial = cfg.get("trial") or {}
        out["WANDB_PROJECT"] = str(trial.get("wandb_project") or "smollm-gsm8k-sft-optuna")
        base_path = Path(cfg.get("base_config") or "configs/sft.yaml")
        if not base_path.is_absolute():
            base_path = ROOT / base_path
        if base_path.exists():
            w = (_load(base_path).get("wandb") or {})
            if w.get("base_url"):
                out["WANDB_BASE_URL"] = str(w["base_url"])
            if w.get("entity"):
                out["WANDB_ENTITY"] = str(w["entity"])
        return out

    w = cfg.get("wandb") or {}
    out["WANDB_BASE_URL"] = str(w.get("base_url") or out["WANDB_BASE_URL"])
    out["WANDB_PROJECT"] = str(w.get("project") or out["WANDB_PROJECT"])
    if w.get("entity"):
        out["WANDB_ENTITY"] = str(w["entity"])
    if w.get("run_name"):
        out["WANDB_NAME"] = str(w["run_name"])
    return out


def check_logins(base_url: str) -> None:
    from huggingface_hub import whoami

    info = whoami()
    print(f"HF ok — {info.get('name') or info.get('fullname')}", file=sys.stderr)

    import wandb

    ok = wandb.login(host=base_url, prompt=False)
    if not ok:
        raise SystemExit(
            f"WandB not logged in for {base_url}. Run:\n  WANDB_BASE_URL={base_url} wandb login"
        )
    print(f"WandB ok — host={base_url}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--mode", choices=("sft", "optuna", "grpo"), default="sft")
    parser.add_argument("--check", action="store_true", help="Validate HF + WandB logins")
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    env = resolve_wandb(config_path, mode=args.mode)
    if args.check:
        check_logins(env["WANDB_BASE_URL"])
    for k, v in env.items():
        print(f"{k}={v}")


if __name__ == "__main__":
    main()
