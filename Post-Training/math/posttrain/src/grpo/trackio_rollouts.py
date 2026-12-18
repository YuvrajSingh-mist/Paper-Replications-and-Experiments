"""Trackio Tables + Traces for GRPO rollouts (train + eval).

TRL logs a ``completions`` table when ``log_completions=true``. Reward funcs add
``gold`` / ``extracted`` via ``log_extra``. This mixin also emits:
  - ``eval_completions`` table on eval (train keeps TRL's ``completions``)
  - one Trackio ``Trace`` per sample (full prompt + completion + reward meta)
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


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

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "train" if self.model.training else "eval"
        super().log(logs, start_time)  # type: ignore[misc]

        if not bool(getattr(self, "log_completions", False)):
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
                "advantage": advantages[i] if i < len(advantages) else None,
            }
            for name, vals in reward_cols.items():
                row[f"reward/{name}"] = vals[i] if i < len(vals) else None
            for name, vals in extra_cols.items():
                row[name] = vals[i] if i < len(vals) else None
            ans = row.get("reward/answer_reward")
            fmt = row.get("reward/format_reward")
            if ans is not None or fmt is not None:
                try:
                    a = float(ans) if ans is not None else 0.0
                    f = float(fmt) if fmt is not None else 0.0
                    row["reward_total"] = a + f
                except (TypeError, ValueError):
                    row["reward_total"] = None
            rows.append(row)

        # TRL already logged train as ``completions``; add a clear eval table key.
        if mode == "eval":
            self._log_rollout_table("eval_completions", rows, step, report_to)
            # Also refresh a readable train-style key for dashboards that filter by name.
            self._log_rollout_table("completions_eval", rows, step, report_to)
        else:
            # Enriched re-log (includes gold/extracted columns from log_extra).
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
