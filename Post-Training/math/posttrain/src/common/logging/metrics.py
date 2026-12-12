"""Trainer callbacks: metrics.jsonl + Trackio hygiene (drop token-acc, add throughput)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

# Teacher-forcing top-1 ≠ GSM8K answer accuracy — drop from dashboards.
_DROP_METRIC_KEYS = frozenset(
    {
        "mean_token_accuracy",
        "eval_mean_token_accuracy",
        "train_mean_token_accuracy",
    }
)


def enrich_and_filter_logs(logs: dict[str, Any], *, t0: float | None) -> None:
    """Mutate Trainer log dict in-place: drop token-acc, add throughput / elapsed."""
    for k in list(logs):
        if k in _DROP_METRIC_KEYS or k.endswith("mean_token_accuracy"):
            logs.pop(k, None)

    eval_tok = logs.get("eval_num_tokens")
    eval_rt = logs.get("eval_runtime")
    if eval_tok is not None and eval_rt and float(eval_rt) > 0 and "eval_tokens_per_second" not in logs:
        logs["eval_tokens_per_second"] = round(float(eval_tok) / float(eval_rt), 3)

    if t0 is not None:
        logs["elapsed_sec"] = round(time.time() - t0, 3)


class MetricsHygieneCallback(TrainerCallback):
    """Run *first*: strip token-acc; ensure throughput + elapsed hit Trackio / jsonl."""

    def __init__(self) -> None:
        self._t0: float | None = None

    def on_train_begin(self, args, state, control, **kwargs):  # noqa: ANN001
        self._t0 = time.time()
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ANN001
        if logs:
            enrich_and_filter_logs(logs, t0=self._t0)
        return control


class JsonlMetricsCallback(TrainerCallback):
    """Append every Trainer ``on_log`` dict to ``metrics.jsonl`` (step-aligned)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()
        self._t0: float | None = None

    def on_train_begin(self, args, state, control, **kwargs):  # noqa: ANN001
        self._t0 = time.time()
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ANN001
        if not logs:
            return control
        enrich_and_filter_logs(logs, t0=self._t0)
        row: dict[str, Any] = {
            "step": int(state.global_step),
            "epoch": float(state.epoch) if state.epoch is not None else None,
            "ts_utc": datetime.now(timezone.utc).isoformat(),
        }
        for k, v in logs.items():
            if isinstance(v, (int, float)):
                row[k] = float(v)
            elif v is None or isinstance(v, str):
                row[k] = v
            else:
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    row[k] = str(v)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return control
