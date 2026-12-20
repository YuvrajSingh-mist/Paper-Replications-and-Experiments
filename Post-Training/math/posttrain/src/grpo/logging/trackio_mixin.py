"""GRPOTrainer mixin emitting EOS/length/latency metrics, tables, and Traces."""

from __future__ import annotations

from typing import Any

import torch
from transformers import GenerationConfig

from grpo.logging.rollout_tables import build_rollout_rows, log_rollout_table, log_rollout_traces


class TrackioRolloutLoggingMixin:
    """Emit EOS-first truncation stats, latency, staleness, tables, and Trackio Traces."""

    trackio_traces: bool = True
    trackio_max_traces_per_log: int = 0
    log_completions_every_steps: int = 1

    def _eos_id_set(self) -> set[int]:
        eos_ids: set[int] = set(int(x) for x in (getattr(self, "eos_token_ids", None) or []))
        tok = getattr(self, "_tokenizer", None) or getattr(self, "processing_class", None)
        tok_eos = getattr(tok, "eos_token_id", None)
        if isinstance(tok_eos, int):
            eos_ids.add(tok_eos)
        elif isinstance(tok_eos, (list, tuple, set)):
            eos_ids.update(int(x) for x in tok_eos)
        return eos_ids

    def _record_rollout_metrics(
        self,
        mode: str,
        prompt_ids: list[list[int]] | None,
        completion_ids: list[list[int]],
        tool_mask: list[list[int]] | None,
        extra: dict[str, Any],
    ) -> None:
        max_len = int(getattr(self, "max_completion_length", 0) or 0)
        prompt_lens = [len(pids) for pids in prompt_ids] if prompt_ids else [0] * len(completion_ids)
        lens = [int(sum(m)) for m in tool_mask] if tool_mask is not None else [len(ids) for ids in completion_ids]
        eos_ids = self._eos_id_set()
        finish_reasons = extra.get("finish_reason")

        eos_flags, hit_flags = [], []
        for i, (ids, ln) in enumerate(zip(completion_ids, lens, strict=True)):
            fr = finish_reasons[i] if finish_reasons and i < len(finish_reasons) else None
            eos_hit = (bool(ids) and int(ids[-1]) in eos_ids) or (fr == "stop")
            len_hit = (not eos_hit) and ((max_len > 0 and ln >= max_len) or (fr == "length"))
            eos_flags.append(1.0 if eos_hit else 0.0)
            hit_flags.append(1.0 if len_hit else 0.0)

        dev = self.accelerator.device
        self._metrics[mode]["completions/eos_hit_rate"].append(
            self.accelerator.gather(torch.tensor(eos_flags, device=dev)).float().mean().item()
        )
        self._metrics[mode]["completions/length_hit_rate"].append(
            self.accelerator.gather(torch.tensor(hit_flags, device=dev)).float().mean().item()
        )
        for field, metric in (("rollout_latency_ms", "completions/latency_ms"), ("policy_staleness", "completions/policy_staleness")):
            vals = extra.get(field)
            if vals:
                t = torch.tensor([float(x) for x in vals], device=dev)
                self._metrics[mode][metric].append(self.accelerator.gather(t).float().mean().item())

        if getattr(self, "log_completions", False) and hasattr(self, "_log_completion_extra"):
            self._log_completion_extra("prompt_tokens", prompt_lens)
            self._log_completion_extra("completion_tokens", lens)
            self._log_completion_extra("eos_hit", [int(x) for x in eos_flags])
            self._log_completion_extra("length_hit", [int(x) for x in hit_flags])
            for src, col in (
                ("rollout_latency_ms", "latency_ms"), ("rollout_worker", "worker"),
                ("rollout_model", "model"), ("policy_version", "policy_version"),
                ("policy_staleness", "policy_staleness"),
            ):
                if extra.get(src):
                    self._log_completion_extra(col, extra[src])

    def _generate(self, prompts: list[Any]):
        is_eval_local = (not self.model.training) and (getattr(self, "rollout_func", None) is None)
        orig_cfg, orig_kw = getattr(self, "generation_config", None), getattr(self, "generation_kwargs", None)
        if is_eval_local and orig_cfg is not None:
            tok = getattr(self, "_tokenizer", None) or getattr(self, "processing_class", None)
            eval_kw: dict[str, Any] = {
                "max_new_tokens": int(self.max_completion_length), "do_sample": False,
                "pad_token_id": getattr(tok, "pad_token_id", None), "bos_token_id": getattr(tok, "bos_token_id", None),
                "eos_token_id": getattr(self, "eos_token_ids", None),
                "temperature": None, "top_p": None, "top_k": None, "min_p": None,
                "cache_implementation": getattr(self.args, "cache_implementation", None),
            }
            self.generation_kwargs = eval_kw
            self.generation_config = GenerationConfig(
                max_new_tokens=int(self.max_completion_length), do_sample=False,
                pad_token_id=eval_kw["pad_token_id"], bos_token_id=eval_kw["bos_token_id"],
                eos_token_id=eval_kw["eos_token_id"], cache_implementation=eval_kw["cache_implementation"],
                disable_compile=True,
            )
        try:
            out = super()._generate(prompts)  # type: ignore[misc]
        finally:
            if is_eval_local and orig_cfg is not None:
                self.generation_config, self.generation_kwargs = orig_cfg, orig_kw

        extra_fields = out[5] if len(out) > 5 and isinstance(out[5], dict) else None
        popped = {
            k: extra_fields.pop(k, None) if extra_fields is not None else None
            for k in ("finish_reason", "rollout_latency_ms", "rollout_worker", "rollout_model", "policy_version", "policy_staleness")
        }
        if out[1]:
            mode = "train" if self.model.training else "eval"
            self._record_rollout_metrics(mode, out[0], out[1], out[2], popped)
        return out

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "train" if self.model.training else "eval"
        want_completions = bool(getattr(self, "log_completions", False))
        self.log_completions = False
        try:
            super().log(logs, start_time)  # type: ignore[misc]
        finally:
            self.log_completions = want_completions

        if not want_completions or not getattr(self, "accelerator", None) or not self.accelerator.is_main_process:
            return
        step = int(self.state.global_step)
        every = max(1, int(getattr(self, "log_completions_every_steps", 1) or 1))
        if mode == "train" and every > 1 and step > 1 and (step % every != 0):
            return
        prompts = list(self._logs["prompt"])
        report_to = list(getattr(self.args, "report_to", None) or [])
        if not prompts or ("trackio" not in report_to and "wandb" not in report_to):
            return

        completions = list(self._logs["completion"])
        rows = build_rollout_rows(
            mode, step, prompts, completions, list(self._logs["advantages"]),
            {name: list(vals) for name, vals in self._logs["rewards"].items()},
            {name: list(vals) for name, vals in self._logs["extra"].items()},
        )
        if mode == "eval":
            log_rollout_table("eval_completions", rows, step, report_to)
            log_rollout_table("completions_eval", rows, step, report_to)
        else:
            log_rollout_table("completions", rows, step, report_to)
        if getattr(self, "trackio_traces", True) and "trackio" in report_to:
            log_rollout_traces(mode, step, prompts, completions, rows, max_traces=int(getattr(self, "trackio_max_traces_per_log", 0) or 0))
