"""Research-friendly logging: console + per-run train.log + metrics.jsonl."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import TrainerCallback


def setup_run_logging(run_dir: Path, *, logger_name: str = "posttrain") -> logging.Logger:
    """Attach console + file handlers for this run (idempotent per path)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for h in list(logger.handlers):
        if isinstance(h, logging.FileHandler):
            logger.removeHandler(h)
            h.close()

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        sh.setLevel(logging.INFO)
        logger.addHandler(sh)

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        if isinstance(h, logging.FileHandler) and Path(getattr(h, "baseFilename", "")) == log_path.resolve():
            break
    else:
        root_fh = logging.FileHandler(log_path, encoding="utf-8")
        root_fh.setFormatter(fmt)
        root_fh.setLevel(logging.INFO)
        root.addHandler(root_fh)

    logger.info("run log → %s", log_path)
    return logger


def write_run_snapshot(run_dir: Path, payload: dict[str, Any]) -> Path:
    """Persist the exact config/hparams used for this run (reproducibility)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "run_snapshot.json"
    blob = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    path.write_text(json.dumps(blob, indent=2, default=str) + "\n", encoding="utf-8")
    return path


class JsonlMetricsCallback(TrainerCallback):
    """Append every Trainer ``on_log`` dict to ``metrics.jsonl`` (step-aligned)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()

    def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ANN001
        if not logs:
            return control
        row: dict[str, Any] = {
            "step": int(state.global_step),
            "epoch": float(state.epoch) if state.epoch is not None else None,
            "ts_utc": datetime.now(timezone.utc).isoformat(),
        }
        for k, v in logs.items():
            if isinstance(v, (int, float)):
                row[k] = float(v)
            elif v is None or isinstance(v, str):
                row[k] = v
            else:
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    row[k] = str(v)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return control
