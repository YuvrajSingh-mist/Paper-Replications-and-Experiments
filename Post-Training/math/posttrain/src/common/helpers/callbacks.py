"""Shared Trainer callbacks (MPS hygiene, Optuna pruning)."""

from __future__ import annotations

import gc
import logging
from typing import Any

import optuna
import torch
from transformers import TrainerCallback

logger = logging.getLogger("common.helpers.callbacks")


class MpsCacheCallback(TrainerCallback):
    """Periodic MPS cache clear — long runs otherwise fragment and die on loss.item().

    ``empty_cache`` can surface *async* OOM from a prior step; never let that kill the run.
    """

    def __init__(self, every_steps: int = 10) -> None:
        self.every_steps = every_steps

    def on_step_end(self, args, state, control, **kwargs):  # noqa: ANN001
        if not (
            torch.backends.mps.is_available()
            and state.global_step
            and state.global_step % self.every_steps == 0
        ):
            return control
        try:
            gc.collect()
            torch.mps.synchronize()
            torch.mps.empty_cache()
        except RuntimeError as e:
            logger.warning("mps cache clear skipped at step=%s: %s", state.global_step, e)
        return control


class OptunaPruningCallback(TrainerCallback):
    """Report ``eval_loss`` each eval; stop early if Optuna's pruner says so.

    Only attached when ``train_from_config(..., optuna_trial=trial)`` — full SFT leaves
    ``optuna_trial=None`` and never registers this callback.
    """

    def __init__(self, trial: Any, metric: str = "eval_loss") -> None:
        self.trial = trial
        self.metric = metric

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):  # noqa: ANN001
        if not metrics or self.metric not in metrics:
            return control
        value = float(metrics[self.metric])
        self.trial.report(value, step=int(state.global_step))
        if self.trial.should_prune():
            logger.info(
                "optuna prune trial=%s step=%s %s=%.6f",
                self.trial.number,
                state.global_step,
                self.metric,
                value,
            )
            raise optuna.TrialPruned(
                f"trial {self.trial.number} pruned at step {state.global_step} "
                f"({self.metric}={value:.6f})"
            )
        return control
