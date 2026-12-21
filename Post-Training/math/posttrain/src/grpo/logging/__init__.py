"""GRPO Trackio logging helpers, metric grouping, and rollout mixin."""

from grpo.logging.rollout_format import as_messages, as_text, strip_images
from grpo.logging.rollout_tables import build_rollout_rows, log_rollout_table, log_rollout_traces
from grpo.logging.trackio_groups import group_trackio_metrics, install_grouped_trackio_callback
from grpo.logging.trackio_mixin import TrackioRolloutLoggingMixin

__all__ = [
    "TrackioRolloutLoggingMixin", "as_messages", "as_text", "build_rollout_rows",
    "group_trackio_metrics", "install_grouped_trackio_callback",
    "log_rollout_table", "log_rollout_traces", "strip_images",
]
