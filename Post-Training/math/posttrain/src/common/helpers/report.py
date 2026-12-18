"""Tracking ``report_to`` resolution from train YAML."""

from __future__ import annotations

from typing import Any


def resolve_report_to(cfg: dict[str, Any], report_to: list[str] | None = None) -> list[str]:
    """Build Trainer ``report_to`` from explicit override or ``tracking.backend``."""
    if report_to is not None:
        return list(report_to)
    track = cfg.get("tracking") or {}
    backend = str(track.get("backend") or "trackio").lower()
    if backend in {"none", "off", "false"}:
        return ["none"]
    reporters = [backend]
    if track.get("also_wandb") and "wandb" not in reporters:
        reporters.append("wandb")
    return reporters
