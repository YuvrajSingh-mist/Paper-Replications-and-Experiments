#!/usr/bin/env python3
"""Optuna LR sweep. Driven by configs/sft_optuna.yaml (SFT today; same layout for GRPO later)."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import optuna
import yaml
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from sft.train import load_config, train_from_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("sweep.optuna_lr")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SWEEP = PROJECT_ROOT / "configs" / "sft_optuna.yaml"


def _resolve(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _suggest_lr(trial: optuna.Trial, space: dict[str, Any]) -> float:
    low = float(space["low"])
    high = float(space["high"])
    if bool(space.get("log", True)):
        return trial.suggest_float("learning_rate", low, high, log=True)
    return trial.suggest_float("learning_rate", low, high)


def _make_pruner(study_cfg: dict[str, Any]) -> optuna.pruners.BasePruner | None:
    raw = study_cfg.get("pruner") or {}
    if raw is False or (isinstance(raw, dict) and raw.get("enabled") is False):
        return None
    kind = str(raw.get("type", "median")).lower() if isinstance(raw, dict) else "median"
    if kind in {"none", "off", "disabled"}:
        return None
    if kind != "median":
        raise ValueError(f"unsupported pruner type: {kind}")
    cfg = raw if isinstance(raw, dict) else {}
    return MedianPruner(
        n_startup_trials=int(cfg.get("n_startup_trials", 2)),
        n_warmup_steps=int(cfg.get("n_warmup_steps", 0)),
        interval_steps=int(cfg.get("interval_steps", 1)),
    )


def run_study(sweep_cfg: dict[str, Any]) -> optuna.Study:
    base = load_config(_resolve(sweep_cfg["base_config"]))
    study_cfg = sweep_cfg["study"]
    trial_cfg = sweep_cfg["trial"]
    search = sweep_cfg["search"]

    storage_path = _resolve(study_cfg["storage"])
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{storage_path}"

    sampler = TPESampler(seed=int(study_cfg.get("seed", 42)))
    pruner = _make_pruner(study_cfg)
    logger.info("pruner=%s", type(pruner).__name__ if pruner else "None")
    study = optuna.create_study(
        study_name=str(study_cfg["name"]),
        direction=str(study_cfg.get("direction", "minimize")),
        storage=storage,
        load_if_exists=True,
        sampler=sampler,
        pruner=pruner,
    )

    output_root = _resolve(trial_cfg["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    import os

    track = sweep_cfg.get("tracking") or {}
    project = str(
        trial_cfg.get("trackio_project")
        or track.get("project")
        or "smollm-gsm8k-sft-optuna"
    )
    os.environ.setdefault("TRACKIO_PROJECT", project)
    space = trial_cfg.get("trackio_space_id") or track.get("space_id")
    if space:
        os.environ.setdefault("TRACKIO_SPACE_ID", str(space))
    base.setdefault("tracking", {})
    base["tracking"].update(
        {
            "backend": track.get("backend") or "trackio",
            "project": project,
            "space_id": space,
            "also_wandb": bool(track.get("also_wandb", False)),
        }
    )

    raw_max_steps = trial_cfg.get("max_steps", None)
    trial_max_steps = None if raw_max_steps is None else int(raw_max_steps)
    trial_epochs = trial_cfg.get("num_train_epochs")
    trial_epochs_f = float(trial_epochs) if trial_epochs is not None else None
    keep_pruned = bool(trial_cfg.get("keep_pruned_dirs", False))
    keep_files = {
        "metrics.json",
        "metrics.jsonl",
        "final_metrics.json",
        "run_snapshot.json",
        "train.log",
    }

    def objective(trial: optuna.Trial) -> float:
        lr = _suggest_lr(trial, search["learning_rate"])
        trial_dir = output_root / f"trial-{trial.number:03d}"
        if trial_dir.exists():
            shutil.rmtree(trial_dir)
        trial_dir.mkdir(parents=True, exist_ok=True)
        run_name = f"{study_cfg['name']}-t{trial.number}-lr{lr:.2e}"
        logger.info(
            "trial %d lr=%.3e epochs=%s max_steps=%s train_samples=%s → %s",
            trial.number,
            lr,
            trial_epochs_f,
            trial_max_steps,
            trial_cfg.get("max_train_samples"),
            trial_dir,
        )

        try:
            metrics = train_from_config(
                base,
                max_steps=trial_max_steps,
                num_train_epochs=trial_epochs_f,
                learning_rate=lr,
                output_dir=trial_dir,
                run_name=run_name,
                report_to=["trackio"],
                max_train_samples=trial_cfg.get("max_train_samples"),
                max_eval_samples=trial_cfg.get("max_eval_samples"),
                eval_steps=int(trial_cfg["eval_steps"]) if trial_cfg.get("eval_steps") is not None else None,
                logging_steps=int(trial_cfg["logging_steps"]) if trial_cfg.get("logging_steps") is not None else None,
                tracking_extra_config={
                    "optuna_trial": trial.number,
                    "optuna_study": study_cfg["name"],
                    "learning_rate": lr,
                    "max_train_samples": trial_cfg.get("max_train_samples"),
                    "max_eval_samples": trial_cfg.get("max_eval_samples"),
                    "subset_policy": "first_n_hf_order_fixed",
                },
                save_model=False,
                optuna_trial=trial,
            )
        except optuna.TrialPruned:
            if not keep_pruned and trial_dir.exists():
                for child in list(trial_dir.iterdir()):
                    if child.name in keep_files:
                        continue
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    elif child.is_file():
                        child.unlink(missing_ok=True)
            raise

        trial.set_user_attr("metrics", metrics)
        trial.set_user_attr("learning_rate", lr)
        trial.set_user_attr("run_name", run_name)

        if "eval_loss" in metrics:
            value = float(metrics["eval_loss"])
        elif "loss" in metrics:
            value = float(metrics["loss"])
        else:
            raise RuntimeError(f"no loss in metrics: {metrics}")

        record = {
            "trial": trial.number,
            "learning_rate": lr,
            "objective": value,
            "run_name": run_name,
            "max_train_samples": trial_cfg.get("max_train_samples"),
            "subset_policy": "first_n_hf_order_fixed",
            "metrics": metrics,
        }
        (trial_dir / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")
        for child in list(trial_dir.iterdir()):
            if child.name in keep_files:
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            elif child.is_file():
                child.unlink(missing_ok=True)
        logger.info("trial %d → objective=%.6f metrics=%s", trial.number, value, metrics)
        return value

    n_remaining = int(study_cfg["n_trials"])
    n_done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    n_to_run = max(0, n_remaining - n_done)
    logger.info("study=%s complete=%d target=%d running=%d", study_cfg["name"], n_done, n_remaining, n_to_run)
    if n_to_run:
        study.optimize(objective, n_trials=n_to_run)

    best = {
        "best_trial": study.best_trial.number if study.best_trial else None,
        "best_value": study.best_value if study.best_trial else None,
        "best_params": study.best_params if study.best_trial else {},
        "best_learning_rate": (study.best_params or {}).get("learning_rate") if study.best_trial else None,
        "n_trials_complete": len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]),
        "n_trials_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
        "subset_policy": "first_n_hf_order_fixed",
        "max_train_samples": trial_cfg.get("max_train_samples"),
        "trials": [
            {
                "number": t.number,
                "state": t.state.name,
                "value": t.value,
                "learning_rate": (t.params or {}).get("learning_rate") or t.user_attrs.get("learning_rate"),
                "metrics": t.user_attrs.get("metrics"),
            }
            for t in study.trials
        ],
    }
    summary_path = output_root / "best.json"
    summary_path.write_text(json.dumps(best, indent=2) + "\n")
    (output_root / "study_summary.json").write_text(json.dumps(best, indent=2) + "\n")
    logger.info(
        "best → lr=%s eval_loss=%s (trial %s)",
        best["best_learning_rate"],
        best["best_value"],
        best["best_trial"],
    )
    return study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_SWEEP)
    parser.add_argument("--n-trials", type=int, default=None, help="Override study.n_trials")
    args = parser.parse_args()

    sweep_cfg = yaml.safe_load(_resolve(args.config).read_text())
    if args.n_trials is not None:
        sweep_cfg.setdefault("study", {})["n_trials"] = args.n_trials
    run_study(sweep_cfg)


if __name__ == "__main__":
    main()
