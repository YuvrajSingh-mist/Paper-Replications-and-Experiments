"""Shared logging / metrics / Trackio helpers for math post-training (SFT, sweep, GRPO, eval).

Import as ``common.logging`` (not top-level ``logging`` — that is the stdlib).
"""

from common.logging.metrics import JsonlMetricsCallback, MetricsHygieneCallback
from common.logging.runlog import setup_run_logging, write_run_snapshot

__all__ = [
    "JsonlMetricsCallback",
    "MetricsHygieneCallback",
    "setup_run_logging",
    "write_run_snapshot",
]
