"""Project root, YAML load, and path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_config(path: Path) -> dict[str, Any]:
    """Load a YAML config file (empty dict if the file is empty)."""
    with path.open() as f:
        return yaml.safe_load(f) or {}


def resolve_path(p: str | Path) -> Path:
    """Resolve ``p`` relative to ``PROJECT_ROOT`` when not absolute."""
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path
