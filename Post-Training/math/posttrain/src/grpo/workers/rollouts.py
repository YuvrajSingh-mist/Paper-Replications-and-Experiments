"""Remote rollout HTTP client, lookahead loader, and async prefetcher."""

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


def _completion_ids_and_logprobs(choice: dict[str, Any], tokenizer: Any) -> tuple[list[int], list[float]]:
    lp = choice.get("logprobs") or {}
    token_lps, tokens = lp.get("token_logprobs"), lp.get("tokens")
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
        raise ValueError(f"token id expansion length {len(cids)} != logprobs {len(token_lps)}")
    return cids, [float(x) if x is not None else 0.0 for x in token_lps]


def _post_completion(url: str, path: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    resp = requests.post(f"{url.rstrip('/')}{path}", json=payload, timeout=timeout_s)
    if not resp.ok:
        logger.error("worker %s%s failed %s: %s", url, path, resp.status_code, resp.text[:300])
    resp.raise_for_status()
    return resp.json()


def prompts_key(prompts: list[Any]) -> tuple[str, ...]:
    """Hashable key representing a prompt batch."""
    return tuple(p if isinstance(p, str) else repr(p) for p in prompts)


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
    """Fan out HTTP completion requests to vLLM workers and collect ids, logprobs, and timings."""
    tok = tokenizer if tokenizer is not None else trainer.processing_class
    t0 = time.perf_counter()
    prompt_ids = [tok.encode(_render_prompt(p, tok), add_special_tokens=False) for p in prompts]
    t_render = time.perf_counter() - t0

    url_cycle = itertools.cycle(worker_urls)
    jobs = [(idx, pids, next(url_cycle)) for idx, pids in enumerate(prompt_ids)]
    results: dict[int, tuple[list[int], list[float], str | None, float, str]] = {}
    http_latencies: list[float] = []

    def _one(job: tuple[int, list[int], str]) -> tuple[int, list[int], list[float], str | None, float, str]:
        idx, pids, url = job
        payload: dict[str, Any] = {
            "model": lora_name, "prompt": pids, "max_tokens": max_tokens,
            "temperature": temperature, "n": 1, "logprobs": logprobs,
            "return_tokens_as_token_ids": True,
        }
        if top_p is not None:
            payload["top_p"] = top_p
        th0 = time.perf_counter()
        data = _post_completion(url, completion_path, payload, request_timeout_s)
        http_s = time.perf_counter() - th0
        choice = data["choices"][0]
        cids, lps = _completion_ids_and_logprobs(choice, tok)
        return idx, cids, lps, choice.get("finish_reason"), http_s, url

    tw0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for fut in as_completed([pool.submit(_one, job) for job in jobs]):
            idx, cids, lps, fr, http_s, url = fut.result()
            results[idx] = (cids, lps, fr, http_s, url)
            http_latencies.append(http_s)
    t_http_wall = time.perf_counter() - tw0

    out_cids = [results[i][0] for i in range(len(prompts))]
    n_tok = sum(len(c) for c in out_cids)
    wall = time.perf_counter() - t0
    hs = sorted(http_latencies) if http_latencies else [0.0]
    p50, p95 = hs[len(hs) // 2], hs[min(len(hs) - 1, int(0.95 * (len(hs) - 1)))]
    logger.info(
        "rollouts: n=%d workers=%d tokens=%d wall=%.2fs render=%.3fs http_wall=%.2fs http_p50=%.2fs http_p95=%.2fs tok/s=%.1f",
        len(prompts), len(worker_urls), n_tok, wall, t_render, t_http_wall, p50, p95, (n_tok / wall) if wall > 0 else 0.0,
    )
    return {
        "prompt_ids": prompt_ids,
        "completion_ids": out_cids,
        "logprobs": [results[i][1] for i in range(len(prompts))],
        "finish_reason": [results[i][2] for i in range(len(prompts))],
        "rollout_latency_ms": [round(results[i][3] * 1000.0, 1) for i in range(len(prompts))],
        "rollout_worker": [results[i][4] for i in range(len(prompts))],
        "rollout_model": [lora_name] * len(prompts),
    }


class LookaheadTrainLoader:
    """Peek the next GRPO generation batch ahead of consumption."""

    def __init__(self, loader: Any, generate_every: int, on_next_generation_batch: Callable[[list[dict[str, Any]]], None]):
        self.loader = loader
        self.generate_every = max(1, int(generate_every))
        self.on_next_generation_batch = on_next_generation_batch
        for attr in ("dataset", "batch_size", "sampler", "batch_sampler", "num_workers", "collate_fn"):
            if hasattr(loader, attr):
                setattr(self, attr, getattr(loader, attr))

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        it, g, buf = iter(self.loader), self.generate_every, deque()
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


class PrefetchRolloutFunc:
    """Overlap next-batch HTTP rollouts with trainer compute while bounding staleness."""

    def __init__(
        self,
        gen_kwargs: dict[str, Any],
        *,
        eval_gen_kwargs: dict[str, Any] | None = None,
        enabled: bool = True,
        async_sync: Any | None = None,
        max_staleness: int = 16,
    ):
        self._gen_kwargs = gen_kwargs
        self._eval_gen_kwargs = eval_gen_kwargs if eval_gen_kwargs is not None else dict(gen_kwargs, temperature=0.0, top_p=None)
        self.enabled = enabled
        self.async_sync = async_sync
        self.max_staleness = int(max_staleness)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grpo-prefetch")
        self._epoch = 0
        self._next_prompts: list[Any] | None = None
        self._next_key: tuple[str, ...] | None = None
        self._future: Future | None = None
        self._future_key: tuple[str, ...] | None = None
        self._future_prompts: list[Any] | None = None
        self._future_epoch = -1
        self._future_policy_version = 0
        self._cached_key: tuple[str, ...] | None = None
        self._cached_out: dict[str, Any] | None = None

    def set_next_batch(self, batch: list[dict[str, Any]]) -> None:
        if not self.enabled:
            return
        prompts = [ex["prompt"] for ex in batch]
        self._next_prompts = copy.deepcopy(prompts)
        self._next_key = prompts_key(prompts)

    def _clear_future(self) -> None:
        self._future = self._future_key = self._future_prompts = None
        self._future_epoch = -1

    def begin_sync(self) -> None:
        """Drain any in-flight prefetch before blocking weight reloads."""
        if not self.enabled:
            return
        self._epoch += 1
        fut = self._future
        if fut is not None:
            if self._future_prompts is not None:
                self._next_prompts, self._next_key = self._future_prompts, self._future_key
            logger.info("rollouts prefetch: draining in-flight batch before weight sync")
            try:
                fut.result()
            except Exception:  # noqa: BLE001
                pass
        self._clear_future()

    def invalidate(self, trainer: Any | None = None) -> None:
        if not self.enabled:
            return
        self.begin_sync()
        if trainer is not None:
            self._maybe_submit_prefetch(trainer)

    def shutdown(self) -> None:
        self.invalidate()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _tag_policy(self, out: dict[str, Any], n: int, version: int, current_step: int) -> dict[str, Any]:
        staleness = max(0, int(current_step) - int(version))
        out["policy_version"] = [int(version)] * n
        out["policy_staleness"] = [staleness] * n
        return out

    def _current_worker_version(self) -> int:
        return int(self.async_sync.active_worker_step) if self.async_sync is not None else 0

    def stage_cached_rollout(self, prompts: list[Any], out: dict[str, Any]) -> None:
        """Cache pre-filtered rollouts so the immediate ``_generate`` call skips regeneration."""
        self._cached_key, self._cached_out = prompts_key(prompts), out

    def fetch_for_filter(self, prompts: list[Any], trainer: Any) -> dict[str, Any]:
        """Consume prefetch (or generate sync) without submitting the next prefetch yet."""
        return self._fetch_train_batch(prompts, trainer)

    def generate_raw(self, prompts: list[Any], trainer: Any) -> dict[str, Any]:
        """Run one synchronous rollout batch on the active worker version."""
        step = int(getattr(getattr(trainer, "state", None), "global_step", 0) or 0)
        ver = self._current_worker_version()
        return self._tag_policy(generate_rollouts(prompts, trainer, **self._gen_kwargs), len(prompts), ver, step)

    def _fetch_train_batch(self, prompts: list[Any], trainer: Any) -> dict[str, Any]:
        step = int(getattr(getattr(trainer, "state", None), "global_step", 0) or 0)
        key = prompts_key(prompts)
        out: dict[str, Any] | None = None
        used_ver = self._current_worker_version()

        if self.enabled and self._future is not None and self._future_key == key and self._future_epoch == self._epoch:
            fut_ver = self._future_policy_version
            staleness = max(0, step - fut_ver)
            if self.async_sync is not None and self.max_staleness >= 0 and staleness > self.max_staleness:
                logger.warning("rollouts prefetch stale (ver=%d step=%d staleness=%d > max=%d); refreshing", fut_ver, step, staleness, self.max_staleness)
                try:
                    self._future.result()
                except Exception:  # noqa: BLE001
                    pass
                self._clear_future()
                self.async_sync.apply_latest_if_idle(block_for_min_version=max(0, step - self.max_staleness))
            else:
                try:
                    out, used_ver = self._future.result(), fut_ver
                    logger.info("rollouts prefetch hit (%d prompts, ver=v%d, staleness=%d)", len(prompts), fut_ver, staleness)
                except Exception:  # noqa: BLE001
                    logger.exception("rollouts prefetch failed; falling back to sync generate")
                    out = None
                self._clear_future()
        elif self._future is not None and self._future_key != key:
            logger.info("rollouts prefetch miss (prompt mismatch); abandoning in-flight")
            try:
                self._future.result()
            except Exception:  # noqa: BLE001
                pass
            self._clear_future()

        if out is None:
            if self.async_sync is not None:
                used_ver = self.async_sync.apply_latest_if_idle()
            out = generate_rollouts(prompts, trainer, **self._gen_kwargs)
        return self._tag_policy(out, len(prompts), used_ver, step)

    def __call__(self, prompts: list[Any], trainer: Any) -> dict[str, Any]:
        is_train = bool(getattr(trainer.model, "training", True))
        step = int(getattr(getattr(trainer, "state", None), "global_step", 0) or 0)
        key = prompts_key(prompts)

        if is_train and self._cached_out is not None and self._cached_key == key:
            out = self._cached_out
            self._cached_out = self._cached_key = None
        elif is_train:
            out = self._fetch_train_batch(prompts, trainer)
        else:
            used_ver = self._current_worker_version()
            if self.async_sync is not None:
                if self._future is not None:
                    try:
                        self._future.result()
                    except Exception:  # noqa: BLE001
                        pass
                used_ver = self.async_sync.apply_latest_if_idle()
            out = self._tag_policy(generate_rollouts(prompts, trainer, **self._eval_gen_kwargs), len(prompts), used_ver, step)

        if self.enabled and is_train:
            if self.async_sync is not None:
                self.async_sync.apply_latest_if_idle()
            self._maybe_submit_prefetch(trainer)
        return out

    def _maybe_submit_prefetch(self, trainer: Any) -> None:
        if self._next_prompts is None or self._future is not None:
            return
        prompts, key, epoch = self._next_prompts, self._next_key, self._epoch
        assert key is not None
        self._next_prompts = None
        policy_ver = self._current_worker_version()
        tok, kwargs = trainer.processing_class, dict(self._gen_kwargs)
        self._future_key, self._future_prompts, self._future_epoch, self._future_policy_version = key, prompts, epoch, policy_ver
        self._future = self._pool.submit(lambda: generate_rollouts(prompts, trainer, tokenizer=tok, **kwargs))
        logger.info("rollouts prefetch submitted (%d prompts, ver=v%d)", len(prompts), policy_ver)


def make_rollout_func(cfg: dict[str, Any], *, async_sync: Any | None = None) -> PrefetchRolloutFunc | Callable[..., dict[str, Any]]:
    """Build a prefetched or synchronous remote rollout callable."""
    urls = [w["url"] for w in cfg["workers"]]
    roll = cfg.get("rollouts") or {}
    sync_cfg = cfg.get("sync") or {}
    grpo = cfg["grpo"]
    gen_kwargs = dict(
        worker_urls=urls, lora_name=cfg["lora"]["name"],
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
        return PrefetchRolloutFunc(
            gen_kwargs, eval_gen_kwargs=eval_gen_kwargs, enabled=True,
            async_sync=async_sync, max_staleness=int(sync_cfg.get("max_staleness", 16)),
        )

    def _rollout(prompts: list[Any], trainer: Any) -> dict[str, Any]:
        kw = gen_kwargs if bool(getattr(trainer.model, "training", True)) else eval_gen_kwargs
        return generate_rollouts(prompts, trainer, **kw)

    return _rollout


__all__ = [
    "LookaheadTrainLoader", "PrefetchRolloutFunc",
    "_post_completion", "generate_rollouts", "make_rollout_func", "prompts_key",
]
