"""Trackio metric section grouping and callback wrapper for GRPO."""

from __future__ import annotations

from typing import Any

_METRIC_TAIL_MAP: dict[str, str] = {
    "reward": "rewards/total_mean",
    "reward_std": "rewards/total_std",
    "frac_reward_zero_std": "rewards/frac_zero_std",
    "rewards/answer_reward/mean": "rewards/answer_mean",
    "rewards/answer_reward/std": "rewards/answer_std",
    "rewards/format_reward/mean": "rewards/format_mean",
    "rewards/format_reward/std": "rewards/format_std",
    "rewards/overlong_reward/mean": "rewards/overlong_mean",
    "rewards/overlong_reward/std": "rewards/overlong_std",
    "pass@1": "accuracy/pass@1",
    "answer/strict_tag": "accuracy/strict_tag",
    "loss": "optimization/loss",
    "grad_norm": "optimization/grad_norm",
    "learning_rate": "optimization/learning_rate",
    "kl": "optimization/kl",
    "entropy": "optimization/entropy",
    "epoch": "optimization/epoch",
    "global_step": "optimization/global_step",
    "num_tokens": "system/num_tokens",
    "train_tokens_per_second": "system/train_tokens_per_second",
    "elapsed_sec": "system/elapsed_sec",
    "runtime": "system/runtime",
    "samples_per_second": "system/samples_per_second",
    "steps_per_second": "system/steps_per_second",
    "step_time": "system/step_time",
    "prefetch_wait_s": "system/prefetch_wait_s",
}
_KNOWN_SUBSECTIONS = ("rewards/", "accuracy/", "format/", "completions/", "optimization/", "system/")


def group_trackio_metrics(rewritten: dict[str, Any]) -> dict[str, Any]:
    """Map rewritten Trainer logs into flat W&B-style ``<mode>_<section>/<metric>`` keys."""
    grouped: dict[str, Any] = {}
    for key, val in rewritten.items():
        if key.startswith("train/lm_eval/"):
            grouped[key[len("train/") :]] = val
            continue
        if key.startswith("lm_eval/"):
            grouped[key] = val
            continue

        mode, sep, tail = key.partition("/")
        if not sep or mode not in ("train", "eval", "test"):
            grouped[key] = val
            continue

        if tail in _METRIC_TAIL_MAP:
            mapped_tail = _METRIC_TAIL_MAP[tail]
        elif tail.startswith("clip_ratio/"):
            mapped_tail = f"optimization/{tail}"
        elif tail.startswith(_KNOWN_SUBSECTIONS):
            mapped_tail = tail
        elif "/" not in tail:
            mapped_tail = f"other/{tail}"
        else:
            mapped_tail = tail

        section, _, metric_name = mapped_tail.partition("/")
        grouped[f"{mode}_{section}/{metric_name}"] = val
    return grouped


def install_grouped_trackio_callback(trainer: Any) -> list[Any]:
    """Replace TRL's ``TrackioCallback`` with a section-grouped subclass."""
    try:
        from transformers.integrations import TrackioCallback
        from transformers.integrations.integration_utils import rewrite_logs
    except Exception:  # noqa: BLE001
        return []

    class _GroupedTrackioCallback(TrackioCallback):
        def on_log(self, args, state, control, model=None, logs=None, **kwargs):
            single_value_scalars = [
                "train_runtime", "train_samples_per_second", "train_steps_per_second", "train_loss", "total_flos",
            ]
            if not self._initialized:
                self.setup(args, state, model)
            if state.is_world_process_zero and logs:
                non_scalar_logs = {k: v for k, v in logs.items() if k not in single_value_scalars}
                rewritten = rewrite_logs(non_scalar_logs)
                grouped = group_trackio_metrics({**rewritten, "train/global_step": state.global_step})
                self._trackio.log(grouped)

    callbacks = trainer.callback_handler.callbacks
    installed: list[Any] = []
    for idx, cb in enumerate(list(callbacks)):
        if isinstance(cb, TrackioCallback) and not isinstance(cb, _GroupedTrackioCallback):
            grouped_cb = _GroupedTrackioCallback()
            callbacks[idx] = grouped_cb
            installed.append(grouped_cb)
        elif isinstance(cb, _GroupedTrackioCallback):
            installed.append(cb)
    return installed
