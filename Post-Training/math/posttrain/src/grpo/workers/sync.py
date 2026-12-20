"""LoRA weight sync: snapshots, HTTPS/rsync versioned manager, vLLM reload, and callback."""

from __future__ import annotations

import logging
import re
import shlex
import subprocess
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from grpo.workers.adapter_https import AdapterHTTPSServer, build_manifest, ensure_tls_cert, prune_versions, trigger_agent_sync

logger = logging.getLogger(__name__)

_ADAPTER_INFIX = re.compile(r"\.lora_([AB])\.[^.]+\.weight$")
_SSH_OPTS = [
    "-o", "ControlMaster=auto",
    "-o", "ControlPath=/tmp/grpo_cm_%C",
    "-o", "ControlPersist=600",
    "-o", "BatchMode=yes",
    "-o", "StrictHostKeyChecking=no",
]
_ensured_dirs: set[tuple[str, str, str]] = set()
_ensured_lock = threading.Lock()


def expand_remote(path: str, user: str | None = None) -> str:
    """Normalize remote path and expand leading ``~`` for macOS workers."""
    path = path.replace("//", "/")
    if path.startswith("~/") or path == "~":
        home = f"/Users/{user}" if user else "~"
        return home + path[1:]
    return path


def remote_versions_root(remote_adapter_dir: str, user: str | None = None) -> str:
    parent = str(Path(expand_remote(remote_adapter_dir, user).rstrip("/")).parent)
    return f"{parent}/versions"


def _ssh_cmd() -> list[str]:
    return ["ssh", *_SSH_OPTS]


def _rsync_ssh_arg() -> str:
    return " ".join(shlex.quote(tok) for tok in _ssh_cmd())


def _ensure_remote_dir(user: str, host: str, remote_dir: str) -> None:
    key = (user, host, remote_dir)
    with _ensured_lock:
        if key in _ensured_dirs:
            return
    subprocess.run([*_ssh_cmd(), f"{user}@{host}", f"mkdir -p {shlex.quote(remote_dir)}"], check=True, timeout=60)
    with _ensured_lock:
        _ensured_dirs.add(key)


def rsync_adapter(local_dir: Path, user: str, host: str, remote_dir: str) -> None:
    """Rsync ``local_dir`` to ``user@host:remote_dir`` over a reused SSH socket."""
    remote_dir = expand_remote(remote_dir, user).rstrip("/")
    _ensure_remote_dir(user, host, str(Path(remote_dir).parent))
    cmd = ["rsync", "-az", "--delete", "-e", _rsync_ssh_arg(), f"{str(local_dir).rstrip('/')}/", f"{user}@{host}:{remote_dir}/"]
    logger.info("rsync %s → %s@%s:%s/", local_dir, user, host, remote_dir)
    subprocess.run(cmd, check=True, timeout=300)


def prune_remote_versions(user: str, host: str, versions_root: str, keep: int) -> None:
    """Delete oldest ``v<N>`` dirs on a worker (BSD/macOS compatible)."""
    if keep <= 0:
        return
    script = (
        f"cd {shlex.quote(versions_root)} 2>/dev/null || exit 0; "
        f"vers=$(ls -1d v[0-9]* 2>/dev/null | sed 's/^v//' | sort -n); "
        f"total=$(printf '%s\\n' \"$vers\" | grep -c . || true); "
        f"drop=$((total - {keep})); "
        f"if [ \"$drop\" -gt 0 ]; then printf '%s\\n' \"$vers\" | head -n \"$drop\" | while read v; do rm -rf \"v$v\"; done; fi"
    )
    try:
        subprocess.run([*_ssh_cmd(), f"{user}@{host}", script], check=False, timeout=30)
    except Exception as e:  # noqa: BLE001
        logger.debug("prune remote versions failed %s@%s: %s", user, host, e)


def snapshot_lora_state_dict(model: Any) -> dict[str, Any]:
    """Copy trainable LoRA tensors directly to CPU without invoking PEFT config lookups."""
    out: dict[str, Any] = {}
    for name, param in model.named_parameters():
        if "lora_" in name and param.requires_grad:
            key = _ADAPTER_INFIX.sub(r".lora_\1.weight", name)
            out[key] = param.detach().to("cpu", copy=True).contiguous()
    return out


def write_adapter_version(
    version_dir: Path,
    state_dict: dict[str, Any],
    adapter_config_bytes: bytes,
) -> None:
    """Atomically write ``adapter_model.safetensors`` and cached ``adapter_config.json``."""
    from safetensors.torch import save_file as save_safetensors

    version_dir.mkdir(parents=True, exist_ok=True)
    tmp_st = version_dir / ".adapter_model.safetensors.tmp"
    save_safetensors(state_dict, str(tmp_st), metadata={"format": "pt"})
    tmp_st.replace(version_dir / "adapter_model.safetensors")
    cfg_path = version_dir / "adapter_config.json"
    if not cfg_path.is_file():
        cfg_path.write_bytes(adapter_config_bytes)


def wait_healthy(url: str, path: str, retries: int, interval_s: float) -> None:
    """Poll ``url+path`` until HTTP status < 500."""
    health = f"{url.rstrip('/')}{path}"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            if requests.get(health, timeout=5).status_code < 500:
                return
        except Exception as e:  # noqa: BLE001
            last_err = e
        time.sleep(interval_s)
        logger.info("health %s attempt %d/%d", health, attempt, retries)
    raise RuntimeError(f"worker not healthy: {health} ({last_err})")


def unload_lora_adapter(url: str, lora_name: str) -> None:
    """Best-effort unload so reload picks up the new version."""
    try:
        r = requests.post(f"{url.rstrip('/')}/v1/unload_lora_adapter", json={"lora_name": lora_name}, timeout=60)
        if r.status_code in (200, 404):
            logger.info("unload_lora_adapter %s → %s", lora_name, r.status_code)
            return
        logger.warning("unload_lora_adapter %s: %s %s", lora_name, r.status_code, r.text[:200])
    except Exception as e:  # noqa: BLE001
        logger.warning("unload_lora_adapter %s failed: %s", lora_name, e)


def load_lora_adapter(url: str, lora_name: str, remote_adapter_dir: str, *, user: str | None = None) -> None:
    """Unload then reload LoRA adapter on vLLM."""
    lora_path = expand_remote(remote_adapter_dir, user)
    unload_lora_adapter(url, lora_name)
    r = requests.post(
        f"{url.rstrip('/')}/v1/load_lora_adapter",
        json={"lora_name": lora_name, "lora_path": lora_path, "load_inplace": True},
        timeout=120,
    )
    if not r.ok:
        logger.error("load_lora_adapter failed: %s %s", r.status_code, r.text[:500])
    r.raise_for_status()


def maybe_restart_worker(user: str, host: str, restart_cmd: str | None) -> None:
    """Run optional SSH restart command if adapter reload fails."""
    if not restart_cmd:
        return
    logger.warning("falling back to ssh restart on %s", host)
    subprocess.run(["ssh", f"{user}@{host}", restart_cmd], check=True, timeout=180)


def _sync_one(worker: dict[str, Any], local_dir: Path, remote_dir: str, lora_name: str, sync_cfg: dict[str, Any]) -> None:
    t0 = time.perf_counter()
    rsync_adapter(local_dir, worker["user"], worker["host"], remote_dir)
    rsync_s = time.perf_counter() - t0
    t_ld = time.perf_counter()
    try:
        load_lora_adapter(worker["url"], lora_name, remote_dir, user=worker.get("user"))
    except Exception as e:  # noqa: BLE001
        logger.exception("load_lora_adapter failed on %s: %s", worker["url"], e)
        maybe_restart_worker(worker["user"], worker["host"], sync_cfg.get("restart_cmd"))
        wait_healthy(worker["url"], sync_cfg.get("health_path", "/health"), int(sync_cfg.get("health_retries", 30)), float(sync_cfg.get("health_interval_s", 2)))
        t_ld = time.perf_counter()
        load_lora_adapter(worker["url"], lora_name, remote_dir, user=worker.get("user"))
    logger.info("weight sync %s@%s rsync=%.2fs load_lora=%.2fs", worker["user"], worker["host"], rsync_s, time.perf_counter() - t_ld)


def sync_workers(local_adapter_dir: Path, cfg: dict[str, Any]) -> None:
    """Blocking parallel rsync and LoRA reload across all workers."""
    workers = cfg["workers"]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, len(workers)), thread_name_prefix="grpo-sync") as pool:
        for fut in [pool.submit(_sync_one, w, local_adapter_dir, w["remote_adapter_dir"], cfg["lora"]["name"], cfg["sync"]) for w in workers]:
            fut.result()
    logger.info("weight sync all workers wall=%.2fs", time.perf_counter() - t0)


class AsyncWeightSyncManager:
    """Manage background ``https`` or ``rsync`` versioned syncs and idle vLLM swaps."""

    def __init__(self, cfg: dict[str, Any], *, keep_versions: int = 3) -> None:
        self.cfg = cfg
        self.workers = list(cfg["workers"])
        self.lora_name = str(cfg["lora"]["name"])
        self.sync_cfg = cfg.get("sync") or {}
        self.keep_versions = max(2, int(keep_versions))
        self.transport = str(self.sync_cfg.get("transport", "rsync")).lower()
        self.local_versions_root = Path(self.sync_cfg["local_adapter_dir"]).parent / "adapters"
        self.local_versions_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grpo-sync-bg")
        self._pending: tuple[int, Path, dict[str, Any] | None] | None = None
        self._active_future: Future | None = None
        self._latest_synced_step = -1
        self._latest_synced_dirs: dict[str, str] = {}
        self._active_worker_step = 0
        self._shutdown = False
        self._adapter_config_bytes: bytes | None = None
        self._https_server: AdapterHTTPSServer | None = None
        self._ca_cert: Path | None = None
        self._agent_port = int(self.sync_cfg.get("agent_port", 8091))

        if self.transport == "https":
            cert_path, key_path = ensure_tls_cert(Path(self.sync_cfg.get("tls_cert_dir") or "outputs/grpo_tls"))
            self._ca_cert = cert_path
            self._https_server = AdapterHTTPSServer(
                str(self.sync_cfg.get("server_host", "10.10.0.1")),
                int(self.sync_cfg.get("server_port", 8090)),
                self.local_versions_root, cert_path, key_path,
            )
            self._https_server.start()

    def _worker_agent_url(self, worker: dict[str, Any]) -> str:
        return str(worker["agent_url"]) if worker.get("agent_url") else f"https://{urlparse(str(worker['url'])).hostname}:{self._agent_port}"

    def set_initial_version(self, step: int) -> None:
        with self._lock:
            self._active_worker_step = int(step)
            self._latest_synced_step = max(self._latest_synced_step, int(step))

    def set_adapter_config(self, config_path: Path) -> None:
        self._adapter_config_bytes = Path(config_path).read_bytes()

    @property
    def active_worker_step(self) -> int:
        with self._lock:
            return self._active_worker_step

    def submit_version(self, step: int, local_version_dir: Path, state_dict: dict[str, Any] | None = None) -> None:
        with self._lock:
            if self._shutdown:
                return
            self._pending = (int(step), local_version_dir, state_dict)
            if self._active_future is None or self._active_future.done():
                self._active_future = self._pool.submit(self._drain_pending)

    def _transfer_https(self, step: int, local_dir: Path) -> dict[str, str]:
        assert self._https_server is not None and self._ca_cert is not None
        files = build_manifest(local_dir)
        remote_dirs: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=max(1, len(self.workers)), thread_name_prefix="grpo-https-w") as wp:
            futs = [
                (w["url"], wp.submit(
                    trigger_agent_sync, agent_url=self._worker_agent_url(w), version=step,
                    base_url=self._https_server.base_url, files=files, ca_cert=self._ca_cert,
                    keep_versions=self.keep_versions,
                ))
                for w in self.workers
            ]
            for wurl, f in futs:
                remote_dirs[wurl] = str(f.result()["path"])
        return remote_dirs

    def _transfer_rsync(self, step: int, local_dir: Path) -> dict[str, str]:
        remote_dirs: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=max(1, len(self.workers)), thread_name_prefix="grpo-rsync-w") as wp:
            futs = []
            for w in self.workers:
                rdir = f"{remote_versions_root(w['remote_adapter_dir'], w.get('user'))}/v{step}"
                remote_dirs[w["url"]] = rdir
                futs.append(wp.submit(rsync_adapter, local_dir, w["user"], w["host"], rdir))
            for f in futs:
                f.result()
        return remote_dirs

    def _drain_pending(self) -> None:
        while True:
            with self._lock:
                if self._shutdown or self._pending is None:
                    return
                step, local_dir, state_dict = self._pending
                self._pending = None
            t0 = time.perf_counter()
            try:
                if state_dict is not None:
                    assert self._adapter_config_bytes is not None, "adapter_config.json not cached"
                    write_adapter_version(local_dir, state_dict, self._adapter_config_bytes)
                remote_dirs = self._transfer_https(step, local_dir) if self.transport == "https" else self._transfer_rsync(step, local_dir)
                with self._lock:
                    if step >= self._latest_synced_step:
                        self._latest_synced_step, self._latest_synced_dirs = step, remote_dirs
                logger.info("async %s v%d → %d workers done in %.3fs", self.transport, step, len(self.workers), time.perf_counter() - t0)
            except Exception:  # noqa: BLE001
                logger.exception("async %s v%d failed", self.transport, step)

    def apply_latest_if_idle(self, *, block_for_min_version: int | None = None) -> int:
        """Swap workers in parallel to the newest synced version when idle."""
        if block_for_min_version is not None:
            while True:
                with self._lock:
                    if self._latest_synced_step >= block_for_min_version:
                        break
                    fut = self._active_future
                if fut is None or fut.done():
                    break
                fut.result()

        with self._lock:
            target_step, target_dirs, active_step = self._latest_synced_step, dict(self._latest_synced_dirs), self._active_worker_step
        if target_step <= active_step or not target_dirs:
            return active_step

        t0 = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=max(1, len(self.workers)), thread_name_prefix="grpo-swap") as sp:
                for f in [sp.submit(load_lora_adapter, w["url"], self.lora_name, target_dirs[w["url"]], user=w.get("user")) for w in self.workers]:
                    f.result()
            with self._lock:
                self._active_worker_step = target_step
            logger.info("weight swap v%d → v%d (%d workers) wall=%.3fs", active_step, target_step, len(self.workers), time.perf_counter() - t0)
            prune_versions(self.local_versions_root, self.keep_versions, active_version=target_step)
            if self.transport != "https":
                for w in self.workers:
                    prune_remote_versions(w["user"], w["host"], remote_versions_root(w["remote_adapter_dir"], w.get("user")), self.keep_versions)
        except Exception:  # noqa: BLE001
            logger.exception("weight swap v%d → v%d failed; staying on v%d", active_step, target_step, active_step)
        return self.active_worker_step

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown = True
            self._pending = None
        self._pool.shutdown(wait=False, cancel_futures=True)
        if self._https_server is not None:
            self._https_server.stop()
            self._https_server = None


class WeightSyncCallback(TrainerCallback):
    """Trigger adapter sync every ``sync.every_steps``."""

    def __init__(
        self,
        cfg: dict[str, Any],
        model: Any,
        *,
        prefetch: Any | None = None,
        trainer: Any | None = None,
        async_sync: AsyncWeightSyncManager | None = None,
    ):
        self.cfg, self.model = cfg, model
        self.every = int(cfg["sync"].get("every_steps", 0))
        self.local_dir = Path(cfg["sync"]["local_adapter_dir"])
        self.prefetch, self.trainer, self.async_sync = prefetch, trainer, async_sync

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any) -> TrainerControl:
        if self.every <= 0 or state.global_step <= 0 or state.global_step % self.every != 0:
            return control
        unwrapped = self.model.module if hasattr(self.model, "module") else self.model

        if self.async_sync is not None:
            step = int(state.global_step)
            version_dir = self.async_sync.local_versions_root / f"v{step}"
            t0 = time.perf_counter()
            if self.async_sync._adapter_config_bytes is not None:
                sd = snapshot_lora_state_dict(unwrapped)
                logger.info("snapshotted adapter v%d in %.3fs → queuing async %s", step, time.perf_counter() - t0, self.async_sync.transport)
                self.async_sync.submit_version(step, version_dir, state_dict=sd)
            else:
                version_dir.mkdir(parents=True, exist_ok=True)
                unwrapped.save_pretrained(version_dir)
                if (version_dir / "adapter_config.json").is_file():
                    self.async_sync.set_adapter_config(version_dir / "adapter_config.json")
                logger.info("saved adapter v%d in %.2fs → queuing async %s", step, time.perf_counter() - t0, self.async_sync.transport)
                self.async_sync.submit_version(step, version_dir)
            return control

        self.local_dir.mkdir(parents=True, exist_ok=True)
        logger.info("weight sync at step %d → %s", state.global_step, self.local_dir)
        if self.prefetch is not None and hasattr(self.prefetch, "begin_sync"):
            self.prefetch.begin_sync()
        unwrapped.save_pretrained(self.local_dir)
        sync_workers(self.local_dir, self.cfg)
        if self.prefetch is not None and hasattr(self.prefetch, "invalidate"):
            self.prefetch.invalidate(self.trainer)
        return control


__all__ = [
    "AsyncWeightSyncManager", "WeightSyncCallback", "_prune_local_versions", "_rsync_ssh_arg",
    "expand_remote", "load_lora_adapter", "maybe_restart_worker", "prune_remote_versions",
    "remote_versions_root", "rsync_adapter", "snapshot_lora_state_dict", "sync_workers",
    "unload_lora_adapter", "wait_healthy", "write_adapter_version",
]

_prune_local_versions = prune_versions
