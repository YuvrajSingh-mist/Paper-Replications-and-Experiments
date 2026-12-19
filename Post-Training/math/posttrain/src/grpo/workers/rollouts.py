"""HTTP rollouts against vllm-metal OpenAI /v1/completions (multi-worker fan-out).

Optional prefetch overlaps the next HTTP generation batch with trainer compute.
"""

from __future__ import annotations

import copy
import itertools
import logging
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import Any, Callable

import requests

logger = logging.getLogger(__name__)


def _render_prompt(prompt: Any, tokenizer: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list) and hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    raise TypeError(f"Unsupported prompt type: {type(prompt)!r}")


def _completion_ids_and_logprobs(
    choice: dict[str, Any],
    tokenizer: Any,
) -> tuple[list[int], list[float]]:
    """Sampled completion ids + one logprob per vLLM completion token."""
    lp = choice.get("logprobs") or {}
    token_lps = lp.get("token_logprobs")
    tokens = lp.get("tokens")
    if not isinstance(token_lps, list) or not isinstance(tokens, list):
        raise ValueError(f"completion missing token_logprobs/tokens: keys={list(lp.keys())}")
    if len(token_lps) != len(tokens):
        raise ValueError(f"logprobs length mismatch: {len(token_lps)} vs {len(tokens)} tokens")

    cids: list[int] = []
    for tok in tokens:
        if isinstance(tok, str) and tok.startswith("token_id:"):
            cids.append(int(tok.split(":", 1)[1]))
            continue
        cids.extend(tokenizer.encode(str(tok), add_special_tokens=False))

    if len(cids) != len(token_lps):
        raise ValueError(
            f"token id expansion length {len(cids)} != logprobs {len(token_lps)} "
            "(vLLM piece tokens must map 1:1 to logprob steps)"
        )
    lps = [float(x) if x is not None else 0.0 for x in token_lps]
    return cids, lps


def _post_completion(url: str, path: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    resp = requests.post(f"{url.rstrip('/')}{path}", json=payload, timeout=timeout_s)
    if not resp.ok:
        logger.error("worker %s%s failed %s: %s", url, path, resp.status_code, resp.text[:300])
    resp.raise_for_status()
    return resp.json()


def _prompts_key(prompts: list[Any]) -> tuple[str, ...]:
    parts: list[str] = []
    for p in prompts:
        if isinstance(p, str):
            parts.append(p)
        else:
            parts.append(repr(p))
    return tuple(parts)


def generate_rollouts(
    prompts: list[Any],
    trainer: Any,
    *,
    worker_urls: list[str],
    lora_name: str,
    max_tokens: int,
    temperature: float,
    top_p: float | None,
    logprobs: int,
    completion_path: str,
    request_timeout_s: float,
    max_workers: int,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """TRL ``rollout_func``: fan-out HTTP completions to vLLM workers.

    Prompts are tokenized on the trainer (``processing_class``) and sent as
    token-id lists so the same ids are used for MPS policy forward. vLLM returns
    one ``token_logprobs`` entry per **generated** token (completion only).
    """
    tok = tokenizer if tokenizer is not None else trainer.processing_class
    t0 = time.perf_counter()
    rendered = [_render_prompt(p, tok) for p in prompts]
    prompt_ids = [tok.encode(t, add_special_tokens=False) for t in rendered]
    t_render = time.perf_counter() - t0

    url_cycle = itertools.cycle(worker_urls)
    jobs = [(idx, pids, next(url_cycle)) for idx, pids in enumerate(prompt_ids)]
    results: dict[int, tuple[list[int], list[float], str | None]] = {}
    http_latencies: list[float] = []

    def _one(job: tuple[int, list[int], str]) -> tuple[int, list[int], list[float], str | None, float]:
        idx, pids, url = job
        payload: dict[str, Any] = {
            "model": lora_name,
            "prompt": pids,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "n": 1,
            "logprobs": logprobs,
            "return_tokens_as_token_ids": True,
        }
        if top_p is not None:
            payload["top_p"] = top_p
        t_http0 = time.perf_counter()
        data = _post_completion(url, completion_path, payload, request_timeout_s)
        http_s = time.perf_counter() - t_http0
        choice = data["choices"][0]
        cids, lps = _completion_ids_and_logprobs(choice, tok)
        finish_reason = choice.get("finish_reason")
        return idx, cids, lps, finish_reason, http_s

    t_http_wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_one, job) for job in jobs]
        for fut in as_completed(futs):
            idx, cids, lps, finish_reason, http_s = fut.result()
            results[idx] = (cids, lps, finish_reason)
            http_latencies.append(http_s)
    t_http_wall = time.perf_counter() - t_http_wall0

    out_completion_ids = [results[i][0] for i in range(len(prompts))]
    out_logprobs = [results[i][1] for i in range(len(prompts))]
    out_finish_reasons = [results[i][2] for i in range(len(prompts))]
    n_tok = sum(len(c) for c in out_completion_ids)
    wall = time.perf_counter() - t0
    http_sorted = sorted(http_latencies) if http_latencies else [0.0]
    p50 = http_sorted[len(http_sorted) // 2]
    p95 = http_sorted[min(len(http_sorted) - 1, int(0.95 * (len(http_sorted) - 1)))]
    logger.info(
        "rollouts: n=%d workers=%d tokens=%d wall=%.2fs render=%.3fs "
        "http_wall=%.2fs http_p50=%.2fs http_p95=%.2fs tok/s=%.1f",
        len(prompts),
        len(worker_urls),
        n_tok,
        wall,
        t_render,
        t_http_wall,
        p50,
        p95,
        (n_tok / wall) if wall > 0 else 0.0,
    )
    return {
        "prompt_ids": prompt_ids,
        "completion_ids": out_completion_ids,
        "logprobs": out_logprobs,
        "finish_reason": out_finish_reasons,
    }


class PrefetchRolloutFunc:
    """Overlaps next-batch HTTP gen with trainer loss/backward."""

    def __init__(
        self,
        gen_kwargs: dict[str, Any],
        *,
        eval_gen_kwargs: dict[str, Any] | None = None,
        enabled: bool = True,
    ):
        self._gen_kwargs = gen_kwargs
        self._eval_gen_kwargs = (
            eval_gen_kwargs
            if eval_gen_kwargs is not None
            else dict(gen_kwargs, temperature=0.0, top_p=None)
        )
        self.enabled = enabled
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grpo-prefetch")
        self._epoch = 0
        self._next_prompts: list[Any] | None = None
        self._next_key: tuple[str, ...] | None = None
        self._future: Future | None = None
        self._future_key: tuple[str, ...] | None = None
        self._future_prompts: list[Any] | None = None
        self._future_epoch: int = -1

    def set_next_batch(self, batch: list[dict[str, Any]]) -> None:
        if not self.enabled:
            return
        prompts = [ex["prompt"] for ex in batch]
        self._next_prompts = copy.deepcopy(prompts)
        self._next_key = _prompts_key(prompts)

    def begin_sync(self) -> None:
        """Drain any in-flight prefetch before workers unload/reload LoRA adapters."""
        if not self.enabled:
            return
        self._epoch += 1
        fut = self._future
        if fut is not None:
            if self._future_prompts is not None:
                self._next_prompts = self._future_prompts
                self._next_key = self._future_key
            logger.info("rollouts prefetch: draining in-flight batch before weight sync")
            try:
                fut.result()
            except Exception:  # noqa: BLE001 — stale policy anyway; will resubmit after sync
                pass
        self._future = None
        self._future_key = None
        self._future_prompts = None
        self._future_epoch = -1

    def invalidate(self, trainer: Any | None = None) -> None:
        if not self.enabled:
            return
        self.begin_sync()
        if trainer is not None:
            self._maybe_submit_prefetch(trainer)

    def shutdown(self) -> None:
        self.invalidate()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def __call__(self, prompts: list[Any], trainer: Any) -> dict[str, Any]:
        is_train = bool(getattr(trainer.model, "training", True))
        key = _prompts_key(prompts)
        out: dict[str, Any] | None = None

        if (
            self.enabled
            and is_train
            and self._future is not None
            and self._future_key == key
            and self._future_epoch == self._epoch
        ):
            try:
                out = self._future.result()
                logger.info("rollouts prefetch hit (%d prompts)", len(prompts))
            except Exception:  # noqa: BLE001
                logger.exception("rollouts prefetch failed; falling back to sync generate")
                out = None
            self._future = None
            self._future_key = None
            self._future_prompts = None
            self._future_epoch = -1
        elif is_train and self._future is not None and self._future_key != key:
            logger.info("rollouts prefetch miss (prompt mismatch); abandoning in-flight")
            self._future = None
            self._future_key = None
            self._future_prompts = None
            self._future_epoch = -1

        if out is None:
            kw = self._gen_kwargs if is_train else self._eval_gen_kwargs
            out = generate_rollouts(prompts, trainer, **kw)

        if self.enabled and is_train:
            self._maybe_submit_prefetch(trainer)
        return out

    def _maybe_submit_prefetch(self, trainer: Any) -> None:
        if self._next_prompts is None or self._future is not None:
            return
        prompts = self._next_prompts
        key = self._next_key
        assert key is not None
        self._next_prompts = None
        epoch = self._epoch
        tok = trainer.processing_class
        kwargs = dict(self._gen_kwargs)

        def _job() -> dict[str, Any]:
            return generate_rollouts(prompts, trainer, tokenizer=tok, **kwargs)

        self._future_key = key
        self._future_prompts = prompts
        self._future_epoch = epoch
        self._future = self._pool.submit(_job)
        logger.info("rollouts prefetch submitted (%d prompts)", len(prompts))


class LookaheadTrainLoader:
    """Peek the next GRPO generation batch for prefetch (RepeatSampler depth)."""

    def __init__(
        self,
        loader: Any,
        generate_every: int,
        on_next_generation_batch: Callable[[list[dict[str, Any]]], None],
    ):
        self.loader = loader
        self.generate_every = max(1, int(generate_every))
        self.on_next_generation_batch = on_next_generation_batch
        for attr in ("dataset", "batch_size", "sampler", "batch_sampler", "num_workers", "collate_fn"):
            if hasattr(loader, attr):
                setattr(self, attr, getattr(loader, attr))

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        it = iter(self.loader)
        g = self.generate_every
        buf: deque = deque()
        for _ in range(g):
            try:
                buf.append(next(it))
            except StopIteration:
                while buf:
                    yield buf.popleft()
                return

        step = 0
        while True:
            try:
                nxt = next(it)
            except StopIteration:
                while buf:
                    yield buf.popleft()
                return
            buf.append(nxt)
            current = buf.popleft()
            if step % g == 0:
                self.on_next_generation_batch(buf[-1])
            yield current
            step += 1


def make_rollout_func(cfg: dict[str, Any]) -> PrefetchRolloutFunc | Callable[..., dict[str, Any]]:
    urls = [w["url"] for w in cfg["workers"]]
    roll = cfg.get("rollouts") or {}
    grpo = cfg["grpo"]
    lora_name = cfg["lora"]["name"]
    gen_kwargs = dict(
        worker_urls=urls,
        lora_name=lora_name,
        max_tokens=int(grpo["max_completion_length"]),
        temperature=float(grpo.get("temperature", 0.7)),
        top_p=float(grpo.get("top_p", 0.95)),
        logprobs=int(roll.get("logprobs", 1)),
        completion_path=str(roll.get("completion_path", "/v1/completions")),
        request_timeout_s=float(roll.get("request_timeout_s", 120)),
        max_workers=int(roll.get("max_workers", 8)),
    )
    raw_eval_top_p = grpo.get("eval_top_p", None)
    eval_gen_kwargs = dict(
        gen_kwargs,
        max_tokens=int(grpo.get("eval_max_completion_length") or grpo["max_completion_length"]),
        temperature=float(grpo.get("eval_temperature", 0.0)),
        top_p=float(raw_eval_top_p) if raw_eval_top_p is not None else None,
    )
    if bool(roll.get("prefetch", True)):
        return PrefetchRolloutFunc(gen_kwargs, eval_gen_kwargs=eval_gen_kwargs, enabled=True)

    def rollout_func(prompts: list[Any], trainer: Any) -> dict[str, Any]:
        is_train = bool(getattr(trainer.model, "training", True))
        kw = gen_kwargs if is_train else eval_gen_kwargs
        return generate_rollouts(prompts, trainer, **kw)

    return rollout_func