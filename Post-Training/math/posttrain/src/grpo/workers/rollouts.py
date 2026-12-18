"""HTTP rollouts against vllm-metal OpenAI /v1/completions (multi-worker fan-out).

Supports overlapping generation: once the current step's rollouts return, a
background prefetch starts the *next* generation batch so vLLM workers stay busy
while the trainer runs loss / backward on the current buffer.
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


def _sampled_logprobs(choice: dict[str, Any]) -> list[float]:
    """Extract per-token logprob of the sampled token from an OpenAI-style choice."""
    lp = choice.get("logprobs") or {}
    token_lps = lp.get("token_logprobs")
    if token_lps is not None:
        return [float(x) if x is not None else 0.0 for x in token_lps]
    content = lp.get("content") or []
    out: list[float] = []
    for step in content:
        if isinstance(step, dict) and "logprob" in step:
            out.append(float(step["logprob"]))
    return out


def _completion_token_ids(choice: dict[str, Any], tokenizer: Any, text: str) -> list[int]:
    if choice.get("token_ids") is not None:
        return [int(t) for t in choice["token_ids"]]
    lp = choice.get("logprobs") or {}
    tokens = lp.get("tokens")
    if tokens:
        ids: list[int] = []
        for tok in tokens:
            if isinstance(tok, str) and tok.startswith("token_id:"):
                ids.append(int(tok.split(":", 1)[1]))
                continue
            enc = tokenizer.encode(tok, add_special_tokens=False)
            ids.extend(enc)
        if ids:
            return ids
    return tokenizer.encode(text, add_special_tokens=False)


def _post_completion(url: str, path: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    resp = requests.post(f"{url.rstrip('/')}{path}", json=payload, timeout=timeout_s)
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
    top_p: float,
    logprobs: int,
    completion_path: str,
    request_timeout_s: float,
    max_workers: int,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """TRL ``rollout_func`` body: fan out HTTP completions to vLLM workers.

    ``prompts`` is already expanded by TRL RepeatSampler (one row per generation).

    Returns:
        Dict with ``prompt_ids``, ``completion_ids``, ``logprobs`` (lists, len = len(prompts)).
    """
    tok = tokenizer if tokenizer is not None else trainer.processing_class
    t0 = time.perf_counter()
    rendered = [_render_prompt(p, tok) for p in prompts]
    prompt_ids = [tok.encode(t, add_special_tokens=False) for t in rendered]
    t_render = time.perf_counter() - t0

    url_cycle = itertools.cycle(worker_urls)
    jobs = [(idx, text, next(url_cycle)) for idx, text in enumerate(rendered)]
    results: dict[int, tuple[list[int], list[float]]] = {}
    http_latencies: list[float] = []

    def _one(job: tuple[int, str, str]) -> tuple[int, list[int], list[float], float]:
        idx, text, url = job
        payload = {
            "model": lora_name,
            "prompt": text,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "n": 1,
            "logprobs": logprobs,
            "return_tokens_as_token_ids": True,
        }
        t_http0 = time.perf_counter()
        data = _post_completion(url, completion_path, payload, request_timeout_s)
        http_s = time.perf_counter() - t_http0
        choice = data["choices"][0]
        text_out = choice.get("text") or ""
        cids = _completion_token_ids(choice, tok, text_out)
        lps = _sampled_logprobs(choice)
        if len(lps) < len(cids):
            lps = lps + [0.0] * (len(cids) - len(lps))
        elif len(lps) > len(cids):
            lps = lps[: len(cids)]
        return idx, cids, lps, http_s

    t_http_wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_one, job) for job in jobs]
        for fut in as_completed(futs):
            idx, cids, lps, http_s = fut.result()
            results[idx] = (cids, lps)
            http_latencies.append(http_s)
    t_http_wall = time.perf_counter() - t_http_wall0

    out_completion_ids = [results[i][0] for i in range(len(prompts))]
    out_logprobs = [results[i][1] for i in range(len(prompts))]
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
    }


class PrefetchRolloutFunc:
    """TRL rollout_func that overlaps next-batch HTTP gen with trainer compute.

    Flow:
      1. Lookahead dataloader peeks the next generation batch → ``set_next_batch``.
      2. Current ``__call__`` returns (prefetch hit or sync gen).
      3. Immediately submits HTTP gen for the peeked next batch on a background
         thread so workers stay busy during loss/backward.
      4. ``invalidate()`` on LoRA weight sync drops in-flight results (stale policy)
         and resubmits the same next prompts against the new adapter.
    """

    def __init__(self, gen_kwargs: dict[str, Any], *, enabled: bool = True):
        self._gen_kwargs = gen_kwargs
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
        """Store prompts for the next generation cycle (does not start HTTP yet)."""
        if not self.enabled:
            return
        prompts = [ex["prompt"] for ex in batch]
        self._next_prompts = copy.deepcopy(prompts)
        self._next_key = _prompts_key(prompts)
        logger.debug("rollouts prefetch: armed next batch (%d prompts)", len(prompts))

    def invalidate(self, trainer: Any | None = None) -> None:
        """Drop in-flight prefetch after weight sync; optionally resubmit with new weights."""
        if not self.enabled:
            return
        self._epoch += 1
        if self._future is not None and self._future_prompts is not None:
            self._next_prompts = self._future_prompts
            self._next_key = self._future_key
            logger.info("rollouts prefetch: invalidated in-flight; will resubmit after sync")
        self._future = None
        self._future_key = None
        self._future_prompts = None
        self._future_epoch = -1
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
        elif self._future is not None and self._future_key != key:
            logger.info("rollouts prefetch miss (prompt mismatch); abandoning in-flight")
            self._future = None
            self._future_key = None
            self._future_prompts = None
            self._future_epoch = -1

        if out is None:
            out = generate_rollouts(prompts, trainer, **self._gen_kwargs)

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
        logger.info("rollouts prefetch submitted (%d prompts) — workers overlap with compute", len(prompts))


class LookaheadTrainLoader:
    """Wrap a GRPO train dataloader so the next generation batch is visible early.

    RepeatSampler repeats each unique generation batch ``generate_every`` times.
    Keeping a deque of that depth means ``buf[-1]`` at the start of a cycle is the
    first batch of the *next* unique prompt set — without consuming past the
    trainer's iterator.
    """

    def __init__(
        self,
        loader: Any,
        generate_every: int,
        on_next_generation_batch: Callable[[list[dict[str, Any]]], None],
    ):
        self.loader = loader
        self.generate_every = max(1, int(generate_every))
        self.on_next_generation_batch = on_next_generation_batch
        # Proxy attrs HF Trainer may read.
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
    """Build a TRL-compatible ``rollout_func`` from ``workers`` + ``rollouts`` + ``grpo`` config.

    Returns:
        ``PrefetchRolloutFunc`` if ``rollouts.prefetch`` is true, else a plain sync callable.
    """
    urls = [w["url"] for w in cfg["workers"]]
    roll = cfg.get("rollouts") or {}
    grpo = cfg["grpo"]
    lora_name = cfg["lora"]["name"]
    gen_kwargs = dict(
        worker_urls=urls,
        lora_name=lora_name,
        max_tokens=int(grpo["max_completion_length"]),
        temperature=float(grpo.get("temperature", 0.7)),
        top_p=float(grpo.get("top_p", 0.96)),
        logprobs=int(roll.get("logprobs", 1)),
        completion_path=str(roll.get("completion_path", "/v1/completions")),
        request_timeout_s=float(roll.get("request_timeout_s", 120)),
        max_workers=int(roll.get("max_workers", 8)),
    )
    prefetch = bool(roll.get("prefetch", True))
    if prefetch:
        return PrefetchRolloutFunc(gen_kwargs, enabled=True)

    def rollout_func(prompts: list[Any], trainer: Any) -> dict[str, Any]:
        return generate_rollouts(prompts, trainer, **gen_kwargs)

    return rollout_func
