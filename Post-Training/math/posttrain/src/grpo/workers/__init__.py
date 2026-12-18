"""Remote rollout workers: HTTP generation + LoRA weight sync (multi-Mac)."""

from grpo.workers.pipeline import PipelinedGRPOTrainer
from grpo.workers.rollouts import PrefetchRolloutFunc, generate_rollouts, make_rollout_func
from grpo.workers.sync import WeightSyncCallback, sync_workers

__all__ = [
    "PipelinedGRPOTrainer",
    "PrefetchRolloutFunc",
    "generate_rollouts",
    "make_rollout_func",
    "WeightSyncCallback",
    "sync_workers",
]
