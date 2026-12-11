"""Remote rollout workers: HTTP generation + LoRA weight sync (multi-Mac)."""

from grpo.workers.rollouts import generate_rollouts, make_rollout_func
from grpo.workers.sync import WeightSyncCallback, sync_workers

__all__ = [
    "generate_rollouts",
    "make_rollout_func",
    "WeightSyncCallback",
    "sync_workers",
]
