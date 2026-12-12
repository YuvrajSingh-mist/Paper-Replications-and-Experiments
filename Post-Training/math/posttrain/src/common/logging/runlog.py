"""Per-run console + train.log + run_snapshot.json."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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
