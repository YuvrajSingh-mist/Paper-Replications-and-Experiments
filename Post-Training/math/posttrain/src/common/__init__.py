"""Shared helpers used across SFT / GRPO / sweep / eval.

- Paths / dtype / report_to / Trainer callbacks: ``common.helpers``
- Logging / Trackio / metrics: ``common.logging``
"""

from common.helpers import (
    PROJECT_ROOT,
    MpsCacheCallback,
    OptunaPruningCallback,
    load_config,
    pick_torch_dtype,
    resolve_path,
    resolve_report_to,
)
from common.logging import (
    JsonlMetricsCallback,
    MetricsHygieneCallback,
    setup_run_logging,
    write_run_snapshot,
)

__all__ = [
    "PROJECT_ROOT",
    "JsonlMetricsCallback",
    "MetricsHygieneCallback",
    "MpsCacheCallback",
    "OptunaPruningCallback",
    "load_config",
    "pick_torch_dtype",
    "resolve_path",
    "resolve_report_to",
    "setup_run_logging",
    "write_run_snapshot",
]
