"""Push LoRA adapters to vllm-metal workers (rsync + /v1/load_lora_adapter)."""

from __future__ import annotations

import logging
import subprocess
import time
from pathlib import Path
from typing import Any

import requests
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

logger = logging.getLogger(__name__)


def _expand_remote(path: str, user: str | None = None) -> str:
    """Normalize remote adapter path; expand leading ~ for the worker user."""
    path = path.replace("//", "/")
    if path.startswith("~/") or path == "~":
        # macOS Mini workers: /Users/<user>/… (avoid sending literal ~ to vLLM).
        home = f"/Users/{user}" if user else "~"
        path = home + path[1:]
    return path


def rsync_adapter(local_dir: Path, user: str, host: str, remote_dir: str) -> None:
    """Rsync ``local_dir`` to ``user@host:remote_dir`` (mkdir remote first)."""
    remote_dir = _expand_remote(remote_dir, user)
    remote = f"{user}@{host}:{remote_dir}/"
    subprocess.run(
        ["ssh", f"{user}@{host}", f"mkdir -p {remote_dir}"],
        check=True,
        timeout=60,
    )
    cmd = [
        "rsync",
        "-az",
        "--delete",
        f"{str(local_dir).rstrip('/')}/",
        remote,
    ]
    logger.info("rsync %s → %s", local_dir, remote)
    subprocess.run(cmd, check=True, timeout=300)


def wait_healthy(url: str, path: str, retries: int, interval_s: float) -> None:
    """Poll ``url+path`` until HTTP status < 500 or raise ``RuntimeError``."""
    health = f"{url.rstrip('/')}{path}"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(health, timeout=5)
            if r.status_code < 500:
                return
        except Exception as e:  # noqa: BLE001 — poll until up
            last_err = e
        time.sleep(interval_s)
        logger.info("health %s attempt %d/%d", health, attempt, retries)
    raise RuntimeError(f"worker not healthy: {health} ({last_err})")


def unload_lora_adapter(url: str, lora_name: str) -> None:
    """Best-effort unload so a fresh load picks up rsynced weights."""
    endpoint = f"{url.rstrip('/')}/v1/unload_lora_adapter"
    try:
        r = requests.post(endpoint, json={"lora_name": lora_name}, timeout=60)
        if r.status_code in (200, 404):
            logger.info("unload_lora_adapter %s → %s", lora_name, r.status_code)
            return
        logger.warning(
            "unload_lora_adapter %s: %s %s", lora_name, r.status_code, r.text[:200]
        )
    except Exception as e:  # noqa: BLE001 — best-effort before reload
        logger.warning("unload_lora_adapter %s failed: %s", lora_name, e)


def load_lora_adapter(
    url: str,
    lora_name: str,
    remote_adapter_dir: str,
    *,
    user: str | None = None,
) -> None:
    """vLLM / vllm-metal runtime LoRA reload (needs VLLM_ALLOW_RUNTIME_LORA_UPDATING=1).

    vllm-metal often ignores load_inplace and 400s when the name is already mounted —
    unload then load is the reliable path. Absolute lora_path required (no ~).
    """
    lora_path = _expand_remote(remote_adapter_dir, user)
    unload_lora_adapter(url, lora_name)
    endpoint = f"{url.rstrip('/')}/v1/load_lora_adapter"
    payload = {
        "lora_name": lora_name,
        "lora_path": lora_path,
        "load_inplace": True,
    }
    logger.info("load_lora_adapter %s %s", endpoint, payload)
    r = requests.post(endpoint, json=payload, timeout=120)
    if not r.ok:
        logger.error("load_lora_adapter failed: %s %s", r.status_code, r.text[:500])
    r.raise_for_status()


def maybe_restart_worker(user: str, host: str, restart_cmd: str | None) -> None:
    if not restart_cmd:
        return
    logger.warning("falling back to ssh restart on %s", host)
    subprocess.run(["ssh", f"{user}@{host}", restart_cmd], check=True, timeout=180)


def sync_workers(local_adapter_dir: Path, cfg: dict[str, Any]) -> None:
    """Rsync adapter to each worker in ``cfg['workers']``, then unload+load LoRA on vLLM."""
    sync_cfg = cfg["sync"]
    lora_name = cfg["lora"]["name"]
    t0 = time.perf_counter()
    for worker in cfg["workers"]:
        t_rs = time.perf_counter()
        rsync_adapter(
            local_adapter_dir,
            worker["user"],
            worker["host"],
            worker["remote_adapter_dir"],
        )
        rsync_s = time.perf_counter() - t_rs
        t_ld = time.perf_counter()
        try:
            load_lora_adapter(
                worker["url"],
                lora_name,
                worker["remote_adapter_dir"],
                user=worker.get("user"),
            )
            load_s = time.perf_counter() - t_ld
        except Exception as e:  # noqa: BLE001
            logger.exception("load_lora_adapter failed on %s: %s", worker["url"], e)
            maybe_restart_worker(worker["user"], worker["host"], sync_cfg.get("restart_cmd"))
            wait_healthy(
                worker["url"],
                sync_cfg.get("health_path", "/health"),
                int(sync_cfg.get("health_retries", 30)),
                float(sync_cfg.get("health_interval_s", 2)),
            )
            t_ld = time.perf_counter()
            load_lora_adapter(
                worker["url"],
                lora_name,
                worker["remote_adapter_dir"],
                user=worker.get("user"),
            )
            load_s = time.perf_counter() - t_ld
        logger.info(
            "weight sync %s@%s rsync=%.2fs load_lora=%.2fs",
            worker["user"],
            worker["host"],
            rsync_s,
            load_s,
        )
    logger.info("weight sync all workers wall=%.2fs", time.perf_counter() - t0)


class WeightSyncCallback(TrainerCallback):
    """Every ``sync.every_steps``: save PEFT adapter, ``sync_workers``, invalidate prefetch."""

    def __init__(
        self,
        cfg: dict[str, Any],
        model: Any,
        *,
        prefetch: Any | None = None,
        trainer: Any | None = None,
    ):
        self.cfg = cfg
        self.model = model
        self.every = int(cfg["sync"].get("every_steps", 0))
        self.local_dir = Path(cfg["sync"]["local_adapter_dir"])
        self.prefetch = prefetch
        self.trainer = trainer

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        if self.every <= 0 or state.global_step <= 0:
            return control
        if state.global_step % self.every != 0:
            return control
        self.local_dir.mkdir(parents=True, exist_ok=True)
        unwrapped = self.model
        if hasattr(unwrapped, "module"):
            unwrapped = unwrapped.module
        logger.info("weight sync at step %d → %s", state.global_step, self.local_dir)
        if self.prefetch is not None and hasattr(self.prefetch, "begin_sync"):
            self.prefetch.begin_sync()
        unwrapped.save_pretrained(self.local_dir)
        sync_workers(self.local_dir, self.cfg)
        if self.prefetch is not None and hasattr(self.prefetch, "invalidate"):
            self.prefetch.invalidate(self.trainer)
        return control
