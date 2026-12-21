"""Remote rollout workers: HTTP generation + LoRA weight sync (multi-Mac)."""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "AsyncWeightSyncManager": "grpo.workers.sync",
    "DynamicBatchFilter": "grpo.workers.pipeline",
    "PipelinedGRPOTrainer": "grpo.workers.pipeline",
    "PrefetchRolloutFunc": "grpo.workers.rollouts",
    "WeightSyncCallback": "grpo.workers.sync",
    "generate_rollouts": "grpo.workers.rollouts",
    "make_rollout_func": "grpo.workers.rollouts",
    "sync_workers": "grpo.workers.sync",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(mod_name), name)
