"""GRPOTrainer subclass adding rollout prefetch and prime-rl dynamic batch filtering."""

from __future__ import annotations

import logging
import math
import random
from typing import Any, Callable

from trl import GRPOTrainer

from grpo.trackio_rollouts import TrackioRolloutLoggingMixin
from grpo.workers.rollouts import LookaheadTrainLoader, PrefetchRolloutFunc

logger = logging.getLogger(__name__)


def _group_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(var)


def _concat_rollouts(parts: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in parts[0]:
        merged: list[Any] = []
        for p in parts:
            if key in p and isinstance(p[key], list):
                merged.extend(p[key])
        out[key] = merged
    return out


def _slice_rollout(out: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    return {k: v[start:end] for k, v in out.items() if isinstance(v, list)}


class DynamicBatchFilter:
    """Drop zero-advantage prompt groups and backfill to keep trainer batch size constant."""

    def __init__(
        self,
        *,
        train_dataset: Any,
        num_generations: int,
        score_fn: Callable[[list[Any], dict[str, Any], Any], list[float]],
        constant_batch_size: bool = True,
        max_backfill_rounds: int = 3,
        std_eps: float = 1e-6,
        seed: int = 42,
    ) -> None:
        self.train_dataset = train_dataset
        self.num_generations = max(1, int(num_generations))
        self.score_fn = score_fn
        self.constant_batch_size = bool(constant_batch_size)
        self.max_backfill_rounds = max(0, int(max_backfill_rounds))
        self.std_eps = float(std_eps)
        self._rng = random.Random(int(seed))
        self._indices: list[int] = []
        self._cursor = 0

    def _draw_examples(self, n: int) -> list[dict[str, Any]]:
        ds_len = len(self.train_dataset)
        if ds_len == 0 or n <= 0:
            return []
        picked: list[dict[str, Any]] = []
        for _ in range(n):
            if self._cursor >= len(self._indices):
                self._indices = list(range(ds_len))
                self._rng.shuffle(self._indices)
                self._cursor = 0
            idx = self._indices[self._cursor]
            self._cursor += 1
            picked.append(dict(self.train_dataset[idx]))
        return picked

    def _score_and_split(
        self,
        inputs: list[dict[str, Any]],
        rollout: dict[str, Any],
        tokenizer: Any,
    ) -> tuple[list[tuple[list[dict[str, Any]], dict[str, Any]]], list[tuple[list[dict[str, Any]], dict[str, Any]]]]:
        g = self.num_generations
        rewards = self.score_fn(inputs, rollout, tokenizer)
        kept: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
        dropped: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
        for start in range(0, len(inputs), g):
            end = min(start + g, len(inputs))
            if end - start < g:
                continue
            grp_std = _group_std(rewards[start:end])
            item = (inputs[start:end], _slice_rollout(rollout, start, end))
            if grp_std > self.std_eps:
                kept.append(item)
            else:
                dropped.append(item)
        return kept, dropped

    def filter_and_backfill(
        self,
        trainer: Any,
        inputs: list[dict[str, Any]],
        rollout_func: Any,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Return ``(filtered_inputs, matching_rollout_dict)`` with non-zero advantage groups."""
        g = self.num_generations
        target_groups = len(inputs) // g
        if target_groups <= 0:
            return inputs, rollout_func([x["prompt"] for x in inputs], trainer)

        tok = trainer.processing_class
        first_rollout = rollout_func.fetch_for_filter([x["prompt"] for x in inputs], trainer)
        kept, dropped = self._score_and_split(inputs, first_rollout, tok)
        total_dropped = len(dropped)
        rounds = 0

        while self.constant_batch_size and len(kept) < target_groups and rounds < self.max_backfill_rounds:
            rounds += 1
            repl_examples = self._draw_examples(target_groups - len(kept))
            if not repl_examples:
                break
            repl_inputs = [ex for ex in repl_examples for _ in range(g)]
            repl_rollout = rollout_func.generate_raw([x["prompt"] for x in repl_inputs], trainer)
            k2, d2 = self._score_and_split(repl_inputs, repl_rollout, tok)
            kept.extend(k2)
            dropped.extend(d2)
            total_dropped += len(d2)

        kept_count = min(len(kept), target_groups)
        selected = kept[:target_groups]
        if self.constant_batch_size and len(selected) < target_groups:
            selected.extend(dropped[: target_groups - len(selected)])
        if not selected:
            selected = dropped[:1]

        total_seen = kept_count + total_dropped
        filter_rate = (total_dropped / total_seen) if total_seen > 0 else 0.0
        if hasattr(trainer, "_metrics") and "train" in trainer._metrics:
            trainer._metrics["train"]["completions/dynamic_filter_rate"].append(filter_rate)
            trainer._metrics["train"]["system/dynamic_kept_groups"].append(float(kept_count))
            trainer._metrics["train"]["system/dynamic_dropped_groups"].append(float(total_dropped))
            trainer._metrics["train"]["system/dynamic_backfill_rounds"].append(float(rounds))

        logger.info(
            "dynamic filter: kept=%d/%d dropped=%d rounds=%d filter_rate=%.2f",
            kept_count, target_groups, total_dropped, rounds, filter_rate,
        )
        out_inputs = [row for grp_in, _ in selected for row in grp_in]
        out_rollout = _concat_rollouts([grp_out for _, grp_out in selected])
        return out_inputs, out_rollout


class PipelinedGRPOTrainer(TrackioRolloutLoggingMixin, GRPOTrainer):
    """``GRPOTrainer`` with lookahead prefetch, prime-rl dynamic filtering, and Trackio logging."""

    dynamic_filter: Any | None = None

    def get_train_dataloader(self) -> Any:
        loader = super().get_train_dataloader()
        rf = self.rollout_func
        if not isinstance(rf, PrefetchRolloutFunc) or not rf.enabled:
            return loader
        generate_every = int(self.args.steps_per_generation) * int(self.num_iterations)
        logger.info("rollouts prefetch: lookahead train loader generate_every=%d", generate_every)
        return LookaheadTrainLoader(loader, generate_every=generate_every, on_next_generation_batch=rf.set_next_batch)

    def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
        rf = getattr(self, "rollout_func", None)
        if (
            self.dynamic_filter is not None
            and getattr(self.model, "training", False)
            and isinstance(rf, PrefetchRolloutFunc)
        ):
            filtered_inputs, filtered_rollout = self.dynamic_filter.filter_and_backfill(self, inputs, rf)
            rf.stage_cached_rollout([x["prompt"] for x in filtered_inputs], filtered_rollout)
            inputs = filtered_inputs
        return super()._generate_and_score_completions(inputs)


__all__ = ["DynamicBatchFilter", "PipelinedGRPOTrainer"]
