"""GRPOTrainer subclass that peeks the next generation batch for rollout prefetch."""

from __future__ import annotations

import logging
from typing import Any

from trl import GRPOTrainer

from grpo.trackio_rollouts import TrackioRolloutLoggingMixin
from grpo.workers.rollouts import LookaheadTrainLoader, PrefetchRolloutFunc

logger = logging.getLogger(__name__)


class PipelinedGRPOTrainer(TrackioRolloutLoggingMixin, GRPOTrainer):
    """``GRPOTrainer`` with ``LookaheadTrainLoader`` + Trackio rollout tables/traces.

    Use when ``rollout_func`` is a ``PrefetchRolloutFunc`` (remote vLLM rollouts).
    """

    def get_train_dataloader(self) -> Any:
        loader = super().get_train_dataloader()
        rf = self.rollout_func
        if not isinstance(rf, PrefetchRolloutFunc) or not rf.enabled:
            return loader
        generate_every = int(self.args.steps_per_generation) * int(self.num_iterations)
        logger.info(
            "rollouts prefetch: lookahead train loader generate_every=%d",
            generate_every,
        )
        return LookaheadTrainLoader(
            loader,
            generate_every=generate_every,
            on_next_generation_batch=rf.set_next_batch,
        )
