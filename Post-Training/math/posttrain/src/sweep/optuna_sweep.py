#!/usr/bin/env python3
"""Optuna HPO runner. Stage + search space come from the sweep YAML (SFT/GRPO/…)."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

import optuna
import yaml
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from common.helpers import PROJECT_ROOT, load_config, resolve_path
from sft.train import train_from_config as sft_train_from_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("sweep.optuna")

DEFAULT_SWEEP = PROJECT_ROOT / "configs" / "sft_optuna.yaml"


def _suggest_params(trial: optuna.Trial, search: dict[str, Any]) -> dict[str, Any]:
    """Build a param dict from an arbitrary ``search:`` block."""
    params: dict[str, Any] = {}
    for name, space in (search or {}).items():
        if not isinstance(space, dict):
            raise ValueError(f"search.{name} must be a mapping, got {type(space)}")
        kind = str(space.get("type") or "float").lower()
        if kind == "float":
            low, high = float(space["low"]), float(space["high"])
            params[name] = trial.suggest_float(name, low, high, log=bool(space.get("log", False)))
        elif kind == "int":
            low, high = int(space["low"]), int(space["high"])
            step = space.get("step")
            params[name] = trial.suggest_int(
                name, low, high, step=int(step) if step is not None else 1, log=bool(space.get("log", False))
            )
        elif kind in {"categorical", "cat"}:
            params[name] = trial.suggest_categorical(name, list(space["choices"]))
        else:
            raise ValueError(f"unsupported search type for {name}: {kind}")
    return params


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


def _apply_sft_search_params(base: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """Copy base cfg and apply Optuna params (LR + optional LoRA r/alpha)."""
    cfg = copy.deepcopy(base)
    if "learning_rate" in params and params["learning_rate"] is not None:
        cfg.setdefault("train", {})["learning_rate"] = float(params["learning_rate"])

    lora_r = params.get("lora_r", params.get("r"))
    lora_alpha = params.get("lora_alpha", params.get("alpha"))
    if lora_r is not None or lora_alpha is not None:
        lora = cfg.setdefault("lora", {})
        lora["enabled"] = True
        if lora_r is not None:
            lora["r"] = int(lora_r)
        if lora_alpha is not None:
            lora["alpha"] = int(lora_alpha)
    return cfg


def _run_sft_trial(
    *,
    base: dict[str, Any],
    trial: optuna.Trial,
    params: dict[str, Any],
    trial_cfg: dict[str, Any],
    trial_dir: Path,
    run_name: str,
    study_name: str,
) -> dict[str, float]:
    raw_max_steps = trial_cfg.get("max_steps", None)
    trial_max_steps = None if raw_max_steps is None else int(raw_max_steps)
    trial_epochs = trial_cfg.get("num_train_epochs")
    trial_epochs_f = float(trial_epochs) if trial_epochs is not None else None

    cfg = _apply_sft_search_params(base, params)
    if trial_cfg.get("_force_lora"):
        lora = dict(cfg.get("lora") or {})
        lora["enabled"] = True
        cfg = {**cfg, "lora": lora}
        if lora.get("hub_model_id"):
            cfg["hub_model_id"] = lora["hub_model_id"]
        if lora.get("tracking_project"):
            tracking = dict(cfg.get("tracking") or {})
            tracking["project"] = lora["tracking_project"]
            cfg["tracking"] = tracking
    # Optional per-study train/data knobs without forking sft.yaml
    overrides = trial_cfg.get("train_overrides") or {}
    if overrides:
        train = dict(cfg.get("train") or {})
        train.update(overrides)
        cfg = {**cfg, "train": train}
    data_overrides = trial_cfg.get("data_overrides") or {}
    if data_overrides:
        data = dict(cfg.get("data") or {})
        data.update(data_overrides)
        cfg = {**cfg, "data": data}
    lr = params.get("learning_rate")
    return sft_train_from_config(
        cfg,
        max_steps=trial_max_steps,
        num_train_epochs=trial_epochs_f,
        learning_rate=float(lr) if lr is not None else None,
        output_dir=trial_dir,
        run_name=run_name,
        report_to=["trackio"],
        max_train_samples=trial_cfg.get("max_train_samples"),
        max_eval_samples=trial_cfg.get("max_eval_samples"),
        eval_steps=int(trial_cfg["eval_steps"]) if trial_cfg.get("eval_steps") is not None else None,
        logging_steps=int(trial_cfg["logging_steps"]) if trial_cfg.get("logging_steps") is not None else None,
        tracking_extra_config={
            "optuna_trial": trial.number,
            "optuna_study": study_name,
            "stage": "sft",
            **params,
            "max_train_samples": trial_cfg.get("max_train_samples"),
            "max_eval_samples": trial_cfg.get("max_eval_samples"),
            "subset_policy": "first_n_hf_order_fixed",
            "lora_enabled": bool((cfg.get("lora") or {}).get("enabled")),
        },
        save_model=False,
        optuna_trial=trial,
        run_mid_inspect=False,
    )


def _run_trial(
    *,
    stage: str,
    base: dict[str, Any],
    trial: optuna.Trial,
    params: dict[str, Any],
    trial_cfg: dict[str, Any],
    trial_dir: Path,
    run_name: str,
    study_name: str,
) -> dict[str, float]:
    if stage == "sft":
        return _run_sft_trial(
            base=base,
            trial=trial,
            params=params,
            trial_cfg=trial_cfg,
            trial_dir=trial_dir,
            run_name=run_name,
            study_name=study_name,
        )
    if stage == "grpo":
        raise ValueError("GRPO Optuna is not supported; tune via configs/grpo.yaml and ./run.sh grpo")
    raise ValueError(f"unknown sweep stage: {stage!r} (expected sft)")


def _objective_value(metrics: dict[str, float], *, direction: str = "minimize") -> float:
    """Pick the study objective from trainer metrics.

    SFT minimizes ``eval_loss``.
    """
    direction = str(direction).lower()
    if direction.startswith("max"):
        for key in ("eval_reward", "reward", "pass@k"):
            if key in metrics:
                return float(metrics[key])
    for key in ("eval_loss", "loss", "eval_reward", "reward"):
        if key in metrics:
            return float(metrics[key])
    raise RuntimeError(f"no usable objective in metrics: {metrics}")


def run_study(sweep_cfg: dict[str, Any]) -> optuna.Study:
    stage = str(sweep_cfg.get("stage") or "sft").lower()
    base = load_config(resolve_path(sweep_cfg["base_config"]))
    study_cfg = sweep_cfg["study"]
    trial_cfg = sweep_cfg["trial"]
    search = sweep_cfg.get("search") or {}
    if not search:
        raise ValueError("sweep config needs a non-empty search: block")

    storage_path = resolve_path(study_cfg["storage"])
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{storage_path}"

    sampler = TPESampler(seed=int(study_cfg.get("seed", 42)))
    pruner = _make_pruner(study_cfg)
    logger.info("stage=%s pruner=%s search=%s", stage, type(pruner).__name__ if pruner else "None", list(search))
    study = optuna.create_study(
        study_name=str(study_cfg["name"]),
        direction=str(study_cfg.get("direction", "minimize")),
        storage=storage,
        load_if_exists=True,
        sampler=sampler,
        pruner=pruner,
    )

    output_root = resolve_path(trial_cfg["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)

    track = sweep_cfg.get("tracking") or {}
    project = str(
        trial_cfg.get("trackio_project")
        or track.get("project")
        or f"mathy-{stage}-optuna"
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

    keep_pruned = bool(trial_cfg.get("keep_pruned_dirs", False))
    keep_files = {
        "metrics.json",
        "metrics.jsonl",
        "final_metrics.json",
        "run_snapshot.json",
        "train.log",
    }

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, search)
        trial_dir = output_root / f"trial-{trial.number:03d}"
        if trial_dir.exists():
            shutil.rmtree(trial_dir)
        trial_dir.mkdir(parents=True, exist_ok=True)
        lr = params.get("learning_rate")
        parts = [f"t{trial.number}"]
        if isinstance(lr, float):
            parts.append(f"lr{lr:.2e}")
        if params.get("lora_r") is not None:
            parts.append(f"r{int(params['lora_r'])}")
        if params.get("lora_alpha") is not None:
            parts.append(f"a{int(params['lora_alpha'])}")
        run_name = f"{study_cfg['name']}-{'-'.join(parts)}"
        logger.info("trial %d stage=%s params=%s → %s", trial.number, stage, params, trial_dir)

        try:
            metrics = _run_trial(
                stage=stage,
                base=base,
                trial=trial,
                params=params,
                trial_cfg=trial_cfg,
                trial_dir=trial_dir,
                run_name=run_name,
                study_name=str(study_cfg["name"]),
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

        value = _objective_value(metrics, direction=str(study_cfg.get("direction", "minimize")))
        trial.set_user_attr("metrics", metrics)
        trial.set_user_attr("params", params)
        trial.set_user_attr("run_name", run_name)
        trial.set_user_attr("stage", stage)

        record = {
            "trial": trial.number,
            "stage": stage,
            "params": params,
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
        "stage": stage,
        "best_trial": study.best_trial.number if study.best_trial else None,
        "best_value": study.best_value if study.best_trial else None,
        "best_params": study.best_params if study.best_trial else {},
        "n_trials_complete": len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]),
        "n_trials_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
        "subset_policy": "first_n_hf_order_fixed",
        "max_train_samples": trial_cfg.get("max_train_samples"),
        "trials": [
            {
                "number": t.number,
                "state": t.state.name,
                "value": t.value,
                "params": t.params or t.user_attrs.get("params"),
                "metrics": t.user_attrs.get("metrics"),
            }
            for t in study.trials
        ],
    }
    (output_root / "best.json").write_text(json.dumps(best, indent=2) + "\n")
    (output_root / "study_summary.json").write_text(json.dumps(best, indent=2) + "\n")
    logger.info("best → params=%s value=%s (trial %s)", best["best_params"], best["best_value"], best["best_trial"])
    return study


def _apply_cli_overrides(sweep_cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Patch study/trial for next-run launches without forking YAML mid-parallel jobs.

    Live studies already loaded their YAML at start — these flags are for *new* runs:
    one shared tree on both Minis; each machine picks study via CONFIG=… and/or flags.
    Separate study.name / .db / output_root so TPE + rsync never mix arms.
    """
    if args.n_trials is not None:
        sweep_cfg.setdefault("study", {})["n_trials"] = args.n_trials
    if args.base_config is not None:
        sweep_cfg["base_config"] = str(args.base_config)

    trial = sweep_cfg.setdefault("trial", {})
    data_ov = dict(trial.get("data_overrides") or {})
    if args.num_fewshot is not None:
        data_ov["num_fewshot"] = int(args.num_fewshot)
    if args.fewshot_seed is not None:
        data_ov["fewshot_seed"] = int(args.fewshot_seed)
    if data_ov:
        trial["data_overrides"] = data_ov

    train_ov = dict(trial.get("train_overrides") or {})
    if getattr(args, "max_length", None) is not None:
        train_ov["max_length"] = int(args.max_length)
    if getattr(args, "packing", None) is not None:
        train_ov["packing"] = bool(args.packing)
    if getattr(args, "batch_size", None) is not None:
        train_ov["per_device_train_batch_size"] = int(args.batch_size)
        train_ov["per_device_eval_batch_size"] = int(args.batch_size)
    if getattr(args, "grad_accum", None) is not None:
        train_ov["gradient_accumulation_steps"] = int(args.grad_accum)
    if train_ov:
        trial["train_overrides"] = train_ov

    if getattr(args, "lora", False):
        # Merge optional search_lora into search; force peft on in each trial.
        search = dict(sweep_cfg.get("search") or {})
        for name, space in (sweep_cfg.get("search_lora") or {}).items():
            search.setdefault(name, space)
        search.setdefault("lora_r", {"type": "categorical", "choices": [8, 16, 32, 64]})
        search.setdefault("lora_alpha", {"type": "categorical", "choices": [16, 32, 64, 128]})
        sweep_cfg["search"] = search
        trial["_force_lora"] = True
        stage = str(sweep_cfg.get("stage") or "sft").lower()
        track = sweep_cfg.setdefault("tracking", {})
        default_lora_proj = f"mathy-{stage}-lora-optuna"
        track.setdefault("project", default_lora_proj)
        trial.setdefault("trackio_project", track.get("project", default_lora_proj))
        if not args.study_tag and args.study_name is None:
            args.study_tag = "lora"

    study = sweep_cfg.setdefault("study", {})
    k = data_ov.get("num_fewshot")
    # Optional tag: rewrite study identity so k=3 vs k=4 (or lora) don't share a DB.
    if args.study_tag:
        tag = str(args.study_tag).strip().replace(" ", "-")
        base_name = str(study.get("name") or "sft-optuna")
        # Avoid double-tagging if name already ends with the tag.
        if not base_name.endswith(tag):
            study["name"] = f"{base_name}-{tag}"
        root = Path(str(trial.get("output_root") or f"outputs/optuna/{study['name']}"))
        trial["output_root"] = str(root.parent / f"{root.name.rstrip('/')}-{tag}" if not root.name.endswith(tag) else root)
        storage = str(study.get("storage") or f"outputs/optuna/{study['name']}.db")
        if storage.endswith(".db") and not Path(storage).stem.endswith(tag):
            study["storage"] = str(Path(storage).with_name(f"{Path(storage).stem}-{tag}.db"))
    elif k is not None and args.auto_study_paths:
        tag = f"k{int(k)}"
        seed = data_ov.get("fewshot_seed", 7)
        study["name"] = f"sft-gsm8k-lr-bs1-bf16-sub2k-{tag}-seed{seed}"
        study["storage"] = f"outputs/optuna/sft-gsm8k-lr-{tag}.db"
        trial["output_root"] = f"outputs/optuna/sft-gsm8k-lr-{tag}"

    if args.study_name is not None:
        study["name"] = str(args.study_name)
    if args.storage is not None:
        study["storage"] = str(args.storage)
    if args.output_root is not None:
        trial["output_root"] = str(args.output_root)
    return sweep_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_SWEEP)
    parser.add_argument("--n-trials", type=int, default=None, help="Override study.n_trials")
    parser.add_argument(
        "--base-config",
        type=Path,
        default=None,
        help="Override base_config (default: configs/sft.yaml)",
    )
    parser.add_argument("--num-fewshot", type=int, default=None, help="Override trial.data_overrides.num_fewshot")
    parser.add_argument("--fewshot-seed", type=int, default=None, help="Override trial.data_overrides.fewshot_seed")
    parser.add_argument("--study-name", type=str, default=None, help="Override study.name")
    parser.add_argument("--storage", type=str, default=None, help="Override study.storage (.db path)")
    parser.add_argument("--output-root", type=str, default=None, help="Override trial.output_root")
    parser.add_argument(
        "--study-tag",
        type=str,
        default=None,
        help="Suffix study name/db/output_root (e.g. k4) so parallel Minis share one tree safely",
    )
    parser.add_argument(
        "--auto-study-paths",
        action="store_true",
        help="From num_fewshot, set study name/storage/output_root to sft-gsm8k-lr-kN (next-run helper)",
    )
    parser.add_argument(
        "--lora",
        action="store_true",
        help="LoRA arm: enable peft + search lora_r/lora_alpha (same sft_optuna.yaml)",
    )
    parser.add_argument("--max-length", type=int, default=None, help="Override trial.train_overrides.max_length")
    pack = parser.add_mutually_exclusive_group()
    pack.add_argument("--packing", dest="packing", action="store_true", default=None, help="Force packing on")
    pack.add_argument("--no-packing", dest="packing", action="store_false", help="Force packing off")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per_device train/eval batch size")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient_accumulation_steps")
    args = parser.parse_args()

    sweep_cfg = yaml.safe_load(resolve_path(args.config).read_text())
    sweep_cfg = _apply_cli_overrides(sweep_cfg, args)
    run_study(sweep_cfg)


if __name__ == "__main__":
    main()
