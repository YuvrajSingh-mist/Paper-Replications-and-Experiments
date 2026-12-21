"""Trackio rollout table and Trace emitters."""

from __future__ import annotations

import logging
from typing import Any

from grpo.logging.rollout_format import as_messages, as_text, strip_images

logger = logging.getLogger(__name__)


def build_rollout_rows(
    mode: str,
    step: int,
    prompts: list[Any],
    completions: list[Any],
    advantages: list[Any],
    reward_cols: dict[str, list[Any]],
    extra_cols: dict[str, list[Any]],
) -> list[dict[str, Any]]:
    """Build flattened per-sample rows for Trackio/W&B rollout tables."""
    rows: list[dict[str, Any]] = []
    for i in range(len(prompts)):
        row: dict[str, Any] = {
            "step": step,
            "mode": mode,
            "prompt": as_text(strip_images(prompts[i])),
            "completion": as_text(strip_images(completions[i])),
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
        ans, fmt = row.get("reward/answer_reward"), row.get("reward/format_reward")
        if ans is not None or fmt is not None:
            try:
                row["reward_total"] = (float(ans) if ans is not None else 0.0) + (float(fmt) if fmt is not None else 0.0)
            except (TypeError, ValueError):
                row["reward_total"] = None
        row["advantage"] = advantages[i] if i < len(advantages) else None
        for name, vals in extra_cols.items():
            if name not in ("extracted", "gold"):
                row[name] = vals[i] if i < len(vals) else None
        rows.append(row)
    return rows


def log_rollout_table(table_key: str, rows: list[dict[str, Any]], step: int, report_to: list[str]) -> None:
    """Log one rollout table to configured Trackio/W&B backends."""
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

            backend.log({table_key: backend.Table(dataframe=pd.DataFrame(rows))}, step=step)
        except Exception:  # noqa: BLE001
            try:
                backend.log({table_key: backend.Table(data=rows)}, step=step)
            except Exception:
                logger.exception("%s table log failed on %s", table_key, name)


def log_rollout_traces(
    mode: str,
    step: int,
    prompts: list[Any],
    completions: list[Any],
    rows: list[dict[str, Any]],
    *,
    max_traces: int = 0,
) -> None:
    """Emit one Trackio ``Trace`` per rollout with latency, worker, and token usage."""
    try:
        import trackio
        from trackio import Trace
    except Exception:  # noqa: BLE001
        return

    trace_rows = rows if max_traces <= 0 else rows[:max_traces]
    for i, row in enumerate(trace_rows):
        try:
            messages = as_messages(prompts[i], completions[i])
            ans_r = row.get("reward/answer_reward")
            latency_ms, worker, model_name = row.get("latency_ms"), row.get("worker"), row.get("model")
            prompt_tok, comp_tok = row.get("prompt_tokens"), row.get("completion_tokens")
            meta = {
                k: v for k, v in {
                    "step": step, "mode": mode, "gold": row.get("gold"), "extracted": row.get("extracted"),
                    "reward/answer_reward": ans_r, "reward/format_reward": row.get("reward/format_reward"),
                    "reward_total": row.get("reward_total"), "advantage": row.get("advantage"),
                    "latency_ms": latency_ms, "worker": worker,
                    "status": "ok" if (isinstance(ans_r, (int, float)) and float(ans_r) > 0) else "miss",
                }.items() if v is not None
            }
            span: dict[str, Any] = {
                "id": f"gen-{step}-{i}",
                "name": "grpo_completion",
                "kind": "generation",
                "input": {"prompt": (row.get("prompt") or "")[:2000]},
                "output": {"completion": (row.get("completion") or "")[:4000], "extracted": row.get("extracted"), "gold": row.get("gold")},
                "metadata": {
                    k: v for k, v in {
                        "answer_reward": ans_r, "format_reward": row.get("reward/format_reward"),
                        "advantage": row.get("advantage"), "worker": worker,
                        "eos_hit": row.get("eos_hit"), "length_hit": row.get("length_hit"),
                    }.items() if v is not None
                },
                "status": meta.get("status", "ok"),
            }
            if latency_ms is not None:
                span["duration_ms"] = latency_ms
            if model_name is not None:
                span["model"] = model_name
            if prompt_tok is not None or comp_tok is not None:
                pt, ct = int(prompt_tok or 0), int(comp_tok or 0)
                span["usage"] = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
            trackio.log({f"{mode}_trace": Trace(messages=messages, metadata=meta, spans=[span])}, step=step)
        except Exception:  # noqa: BLE001
            logger.exception("trackio Trace log failed i=%d step=%d", i, step)
            break
