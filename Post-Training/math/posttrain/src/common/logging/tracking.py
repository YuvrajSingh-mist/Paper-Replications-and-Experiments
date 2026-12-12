"""Trackio / WandB env resolution from train or sweep YAML (shared by SFT + Optuna)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text()) or {}


def resolve_tracking(config_path: Path, *, mode: str) -> dict[str, str]:
    cfg = _load(config_path)
    out: dict[str, str] = {
        "TRACKIO_PROJECT": "mathy-sft",
        "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.0",
    }

    if mode == "optuna":
        trial = cfg.get("trial") or {}
        track = cfg.get("tracking") or trial.get("tracking") or {}
        stage = str(cfg.get("stage") or "sft")
        default_proj = f"mathy-{stage}-optuna"
        out["TRACKIO_PROJECT"] = str(
            trial.get("trackio_project") or track.get("project") or default_proj
        )
        space = trial.get("trackio_space_id") or track.get("space_id")
        if space:
            out["TRACKIO_SPACE_ID"] = str(space)
        if trial.get("report_to_wandb"):
            out["WANDB_BASE_URL"] = "https://api.wandb.ai"
            out["WANDB_PROJECT"] = str(trial.get("wandb_project") or out["TRACKIO_PROJECT"])
        return out

    track = cfg.get("tracking") or {}
    w = cfg.get("wandb") or {}
    out["TRACKIO_PROJECT"] = str(track.get("project") or w.get("project") or out["TRACKIO_PROJECT"])
    if track.get("space_id"):
        out["TRACKIO_SPACE_ID"] = str(track["space_id"])
    if track.get("also_wandb") or (track.get("backend") == "wandb"):
        out["WANDB_BASE_URL"] = str(w.get("base_url") or "https://api.wandb.ai")
        out["WANDB_PROJECT"] = str(w.get("project") or out["TRACKIO_PROJECT"])
        if w.get("entity"):
            out["WANDB_ENTITY"] = str(w["entity"])
    return out


def check_logins(*, need_wandb: bool = False, wandb_host: str = "https://api.wandb.ai") -> None:
    from huggingface_hub import whoami

    info = whoami()
    print(f"HF ok — {info.get('name') or info.get('fullname')}", file=sys.stderr)

    import trackio  # noqa: F401

    print(f"Trackio ok — {trackio.__version__}", file=sys.stderr)

    if need_wandb:
        import wandb

        ok = wandb.login(host=wandb_host, prompt=False)
        if not ok:
            raise SystemExit(
                f"WandB not logged in for {wandb_host}. Run:\n"
                f"  WANDB_BASE_URL={wandb_host} wandb login"
            )
        print(f"WandB ok — host={wandb_host}", file=sys.stderr)


def main() -> None:
    """CLI: emit ``KEY=value`` lines for ``source <(…)`` in train/sweep shells."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--mode", choices=("sft", "optuna", "grpo"), default="sft")
    parser.add_argument("--check", action="store_true", help="Validate HF + Trackio (+ WandB if enabled)")
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    env = resolve_tracking(config_path, mode=args.mode)
    if args.check:
        check_logins(need_wandb="WANDB_PROJECT" in env, wandb_host=env.get("WANDB_BASE_URL", "https://api.wandb.ai"))
    for k, v in env.items():
        print(f"{k}={v}")


if __name__ == "__main__":
    main()
