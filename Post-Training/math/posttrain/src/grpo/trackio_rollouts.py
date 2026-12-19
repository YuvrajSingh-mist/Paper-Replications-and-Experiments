"""Trackio Tables + Traces for GRPO rollouts (train + eval).

TRL logs a ``completions`` table when ``log_completions=true``. Reward funcs add
``gold`` / ``extracted`` via ``log_extra``. This mixin also emits:
  - ``eval_completions`` table on eval (train keeps TRL's ``completions``)
  - one Trackio ``Trace`` per sample (full prompt + completion + reward meta)
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from transformers import GenerationConfig

logger = logging.getLogger(__name__)

# Map flat TRL / custom metric tails into Trackio <mode>/<section>/<metric> subsections.
_METRIC_TAIL_MAP: dict[str, str] = {
    "reward": "rewards/total_mean",
    "reward_std": "rewards/total_std",
    "frac_reward_zero_std": "rewards/frac_zero_std",
    "rewards/answer_reward/mean": "rewards/answer_mean",
    "rewards/answer_reward/std": "rewards/answer_std",
    "rewards/format_reward/mean": "rewards/format_mean",
    "rewards/format_reward/std": "rewards/format_std",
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
    """Organize Trackio metrics into W&B-style top-level ``<mode>_<section>/<metric>`` groups.

    Trackio (and W&B) turn the first prefix before ``/`` into a top-level section
    panel (e.g. ``eval_rewards``, ``eval_accuracy``, ``eval_format``, ``eval_completions``,
    ``train_rewards``, ``train_optimization``, ``lm_eval``).
    """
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
    """Replace ``TrackioCallback`` on ``trainer`` with a grouped-subsection variant."""
    try:
        from transformers.integrations import TrackioCallback
        from transformers.integrations.integration_utils import rewrite_logs
    except Exception:  # noqa: BLE001
        return []

    class _GroupedTrackioCallback(TrackioCallback):
        def on_log(self, args, state, control, model=None, logs=None, **kwargs):
            single_value_scalars = [
                "train_runtime",
                "train_samples_per_second",
                "train_steps_per_second",
                "train_loss",
                "total_flos",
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


def _as_text(messages_or_str: Any) -> str:
    if isinstance(messages_or_str, list):
        parts: list[str] = []
        for m in messages_or_str:
            if isinstance(m, dict):
                role = m.get("role", "")
                content = m.get("content", "")
                if isinstance(content, list):
                    content = " ".join(
                        str(b.get("text", b)) if isinstance(b, dict) else str(b) for b in content
                    )
                parts.append(f"{role}: {content}")
            else:
                parts.append(str(m))
        return "\n".join(parts)
    return str(messages_or_str)


def _as_messages(prompt: Any, completion: Any) -> list[dict[str, Any]]:
    """Build OpenAI-style messages for a Trackio Trace."""
    messages: list[dict[str, Any]] = []
    if isinstance(prompt, list):
        for m in prompt:
            if isinstance(m, dict) and "role" in m:
                content = m.get("content", "")
                if isinstance(content, list):
                    content = " ".join(
                        str(b.get("text", b)) if isinstance(b, dict) else str(b) for b in content
                    )
                messages.append({"role": str(m["role"]), "content": str(content)})
            else:
                messages.append({"role": "user", "content": str(m)})
    else:
        messages.append({"role": "user", "content": str(prompt)})

    if isinstance(completion, list):
        for m in completion:
            if isinstance(m, dict) and m.get("role") == "assistant":
                content = m.get("content", "")
                if isinstance(content, list):
                    content = " ".join(
                        str(b.get("text", b)) if isinstance(b, dict) else str(b) for b in content
                    )
                messages.append({"role": "assistant", "content": str(content)})
                return messages
        messages.append({"role": "assistant", "content": _as_text(completion)})
    else:
        messages.append({"role": "assistant", "content": str(completion)})
    return messages


def _strip(messages: Any) -> Any:
    try:
        from trl.trainer.utils import strip_images_from_messages

        return strip_images_from_messages(messages)
    except Exception:  # noqa: BLE001
        return messages


class TrackioRolloutLoggingMixin:
    """Mixin: on ``log()``, emit enriched ``completions`` / ``eval_completions`` tables + Trackio ``Trace``s."""

    trackio_traces: bool = True
    trackio_max_traces_per_log: int = 0  # 0 = no cap (log every row in this batch)

    def _generate(self, prompts: list[Any]):
        is_eval_local = (not self.model.training) and (getattr(self, "rollout_func", None) is None)
        orig_gen_cfg = getattr(self, "generation_config", None)
        orig_gen_kw = getattr(self, "generation_kwargs", None)
        if is_eval_local and orig_gen_cfg is not None:
            tok = getattr(self, "_tokenizer", None) or getattr(self, "processing_class", None)
            eval_kw: dict[str, Any] = {
                "max_new_tokens": int(self.max_completion_length),
                "do_sample": False,
                "pad_token_id": getattr(tok, "pad_token_id", None),
                "bos_token_id": getattr(tok, "bos_token_id", None),
                "eos_token_id": getattr(self, "eos_token_ids", None),
                "temperature": None,
                "top_p": None,
                "top_k": None,
                "min_p": None,
                "cache_implementation": getattr(self.args, "cache_implementation", None),
            }
            self.generation_kwargs = eval_kw
            self.generation_config = GenerationConfig(
                max_new_tokens=int(self.max_completion_length),
                do_sample=False,
                pad_token_id=eval_kw["pad_token_id"],
                bos_token_id=eval_kw["bos_token_id"],
                eos_token_id=eval_kw["eos_token_id"],
                cache_implementation=eval_kw["cache_implementation"],
                disable_compile=True,
            )
        try:
            out = super()._generate(prompts)  # type: ignore[misc]
        finally:
            if is_eval_local and orig_gen_cfg is not None:
                self.generation_config = orig_gen_cfg
                self.generation_kwargs = orig_gen_kw

        completion_ids = out[1]
        tool_mask = out[2]
        extra_fields = out[5] if len(out) > 5 and isinstance(out[5], dict) else None
        finish_reasons = extra_fields.pop("finish_reason", None) if extra_fields is not None else None
        max_len = int(getattr(self, "max_completion_length", 0) or 0)
        if completion_ids:
            mode = "train" if self.model.training else "eval"
            if tool_mask is not None:
                lens = [int(sum(m)) for m in tool_mask]
            else:
                lens = [len(ids) for ids in completion_ids]

            eos_ids: set[int] = set(int(x) for x in (getattr(self, "eos_token_ids", None) or []))
            tok = getattr(self, "_tokenizer", None) or getattr(self, "processing_class", None)
            tok_eos = getattr(tok, "eos_token_id", None)
            if isinstance(tok_eos, int):
                eos_ids.add(tok_eos)
            elif isinstance(tok_eos, (list, tuple, set)):
                eos_ids.update(int(x) for x in tok_eos)

            eos_flags: list[float] = []
            hit_flags: list[float] = []
            for i, (ids, ln) in enumerate(zip(completion_ids, lens, strict=True)):
                fr = finish_reasons[i] if finish_reasons and i < len(finish_reasons) else None
                # Check EOS first; only if EOS was not hit do we flag max_completion_length truncation.
                eos_hit = (bool(ids) and int(ids[-1]) in eos_ids) or (fr == "stop")
                len_hit = (not eos_hit) and ((max_len > 0 and ln >= max_len) or (fr == "length"))
                eos_flags.append(1.0 if eos_hit else 0.0)
                hit_flags.append(1.0 if len_hit else 0.0)

            eos_tensor = torch.tensor(eos_flags, device=self.accelerator.device)
            hit_tensor = torch.tensor(hit_flags, device=self.accelerator.device)
            agg_eos = self.accelerator.gather(eos_tensor)
            agg_hits = self.accelerator.gather(hit_tensor)
            self._metrics[mode]["completions/eos_hit_rate"].append(agg_eos.float().mean().item())
            self._metrics[mode]["completions/length_hit_rate"].append(agg_hits.float().mean().item())
            if getattr(self, "log_completions", False) and hasattr(self, "_log_completion_extra"):
                self._log_completion_extra("completion_tokens", lens)
                self._log_completion_extra("eos_hit", [int(x) for x in eos_flags])
                self._log_completion_extra("length_hit", [int(x) for x in hit_flags])
        return out

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "train" if self.model.training else "eval"
        want_completions = bool(getattr(self, "log_completions", False))
        # Suppress TRL's raw completions table (logs list[dict] -> [object Object] in Trackio);
        # we log a flattened, readable completions table below.
        self.log_completions = False
        try:
            super().log(logs, start_time)  # type: ignore[misc]
        finally:
            self.log_completions = want_completions

        if not want_completions:
            return
        if not getattr(self, "accelerator", None) or not self.accelerator.is_main_process:
            return

        prompts = list(self._logs["prompt"])
        if not prompts:
            return

        report_to = list(getattr(self.args, "report_to", None) or [])
        if "trackio" not in report_to and "wandb" not in report_to:
            return

        completions = list(self._logs["completion"])
        advantages = list(self._logs["advantages"])
        reward_cols = {name: list(vals) for name, vals in self._logs["rewards"].items()}
        extra_cols = {name: list(vals) for name, vals in self._logs["extra"].items()}
        step = int(self.state.global_step)
        n = len(prompts)

        rows: list[dict[str, Any]] = []
        for i in range(n):
            row: dict[str, Any] = {
                "step": step,
                "mode": mode,
                "prompt": _as_text(_strip(prompts[i])),
                "completion": _as_text(_strip(completions[i])),
            }
            for key in ("extracted", "gold"):
                if key in extra_cols:
                    vals = extra_cols[key]
                    row[key] = vals[i] if i < len(vals) else None
            for name, vals in reward_cols.items():
                if "format" not in name:
                    row[f"reward/{name}"] = vals[i] if i < len(vals) else None
            for name, vals in reward_cols.items():
                if "format" in name:
                    row[f"reward/{name}"] = vals[i] if i < len(vals) else None
            ans = row.get("reward/answer_reward")
            fmt = row.get("reward/format_reward")
            if ans is not None or fmt is not None:
                try:
                    a = float(ans) if ans is not None else 0.0
                    f = float(fmt) if fmt is not None else 0.0
                    row["reward_total"] = a + f
                except (TypeError, ValueError):
                    row["reward_total"] = None
            row["advantage"] = advantages[i] if i < len(advantages) else None
            for name, vals in extra_cols.items():
                if name not in ("extracted", "gold"):
                    row[name] = vals[i] if i < len(vals) else None
            rows.append(row)

        if mode == "eval":
            self._log_rollout_table("eval_completions", rows, step, report_to)
            self._log_rollout_table("completions_eval", rows, step, report_to)
        else:
            self._log_rollout_table("completions", rows, step, report_to)

        if getattr(self, "trackio_traces", True) and "trackio" in report_to:
            self._log_rollout_traces(mode, step, prompts, completions, rows)

    def _log_rollout_table(
        self,
        table_key: str,
        rows: list[dict[str, Any]],
        step: int,
        report_to: list[str],
    ) -> None:
        backends: list[tuple[str, Any]] = []
        if "trackio" in report_to:
            try:
                import trackio

                backends.append(("trackio", trackio))
            except Exception:  # noqa: BLE001
                pass
        if "wandb" in report_to:
            try:
                import wandb

                if wandb.run is not None:
                    backends.append(("wandb", wandb))
            except Exception:  # noqa: BLE001
                pass

        for name, backend in backends:
            try:
                import pandas as pd

                df = pd.DataFrame(rows)
                backend.log({table_key: backend.Table(dataframe=df)}, step=step)
            except Exception:  # noqa: BLE001
                try:
                    backend.log({table_key: backend.Table(data=rows)}, step=step)
                except Exception:
                    logger.exception("%s table log failed on %s", table_key, name)

    def _log_rollout_traces(
        self,
        mode: str,
        step: int,
        prompts: list[Any],
        completions: list[Any],
        rows: list[dict[str, Any]],
    ) -> None:
        try:
            import trackio
            from trackio import Trace
        except Exception:  # noqa: BLE001
            return

        max_traces = int(getattr(self, "trackio_max_traces_per_log", 0) or 0)
        trace_rows = rows if max_traces <= 0 else rows[:max_traces]
        for i, row in enumerate(trace_rows):
            try:
                messages = _as_messages(prompts[i], completions[i])
                ans_r = row.get("reward/answer_reward")
                meta = {
                    "step": step,
                    "mode": mode,
                    "gold": row.get("gold"),
                    "extracted": row.get("extracted"),
                    "reward/answer_reward": ans_r,
                    "reward/format_reward": row.get("reward/format_reward"),
                    "reward_total": row.get("reward_total"),
                    "advantage": row.get("advantage"),
                    "status": "ok" if (isinstance(ans_r, (int, float)) and float(ans_r) > 0) else "miss",
                }
                meta = {k: v for k, v in meta.items() if v is not None}
                spans = [
                    {
                        "id": f"gen-{step}-{i}",
                        "name": "grpo_completion",
                        "kind": "generation",
                        "input": {"prompt": (row.get("prompt") or "")[:2000]},
                        "output": {
                            "completion": (row.get("completion") or "")[:4000],
                            "extracted": row.get("extracted"),
                            "gold": row.get("gold"),
                        },
                        "metadata": {
                            "answer_reward": row.get("reward/answer_reward"),
                            "format_reward": row.get("reward/format_reward"),
                            "advantage": row.get("advantage"),
                        },
                        "status": meta.get("status", "ok"),
                    }
                ]
                trackio.log(
                    {f"{mode}_trace": Trace(messages=messages, metadata=meta, spans=spans)},
                    step=step,
                )
            except Exception:  # noqa: BLE001 — never break training for logging
                logger.exception("trackio Trace log failed i=%d step=%d", i, step)
                break
