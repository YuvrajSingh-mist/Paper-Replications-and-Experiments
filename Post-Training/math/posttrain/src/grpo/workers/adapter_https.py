"""Pure-stdlib HTTPS LoRA adapter server, pull agent, TLS, and manifest helpers."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.request
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CHUNK_BYTES = 1024 * 1024
DEFAULT_SAN_IPS = ("10.10.0.1", "10.10.0.2", "10.10.0.3", "127.0.0.1")


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest for ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(version_dir: Path) -> list[dict[str, Any]]:
    """Sorted file list with sizes and SHA-256 digests."""
    return [
        {"name": p.name, "size": p.stat().st_size, "sha256": sha256_file(p)}
        for p in sorted(version_dir.iterdir())
        if p.is_file() and not p.name.startswith(".")
    ]


def safe_join(root: Path, rel: str) -> Path | None:
    """Resolve ``rel`` inside ``root``, rejecting traversal."""
    if not rel or rel.startswith("/") or ".." in Path(rel).parts:
        return None
    base = root.resolve()
    target = (base / rel).resolve()
    return target if (base == target or base in target.parents) else None


def prune_versions(versions_root: Path, keep: int, *, active_version: int | None = None) -> None:
    """Delete oldest ``v<N>`` dirs, never pruning versions above ``active_version``."""
    if keep <= 0 or not versions_root.is_dir():
        return
    vers = []
    for p in versions_root.iterdir():
        if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit():
            vnum = int(p.name[1:])
            if active_version is None or vnum <= active_version:
                vers.append((vnum, p))
    vers.sort(key=lambda x: x[0])
    for _, p in vers[:-keep]:
        shutil.rmtree(p, ignore_errors=True)


def ensure_tls_cert(
    cert_dir: Path,
    *,
    san_ips: tuple[str, ...] = DEFAULT_SAN_IPS,
    days: int = 365,
) -> tuple[Path, Path]:
    """Create or reuse a self-signed cert/key pair with IP SANs."""
    cert_dir = Path(cert_dir)
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "cert.pem"
    key_path = cert_dir / "key.pem"
    if cert_path.is_file() and key_path.is_file():
        return cert_path, key_path
    san = ",".join(f"IP:{ip}" for ip in san_ips)
    cmd = [
        "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
        "-keyout", str(key_path), "-out", str(cert_path), "-days", str(days),
        "-subj", "/CN=grpo-thunderbolt",
        "-addext", f"subjectAltName={san}",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    os.chmod(key_path, 0o600)
    return cert_path, key_path


def make_client_ssl_context(ca_cert: Path) -> ssl.SSLContext:
    """TLS client context pinned to our self-signed cert."""
    ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(ca_cert))
    ctx.check_hostname = False
    return ctx


def make_server_ssl_context(cert_path: Path, key_path: Path) -> ssl.SSLContext:
    """TLS server context loading cert and private key."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    return ctx


class _AdapterServerHandler(BaseHTTPRequestHandler):
    def __init__(self, *args: Any, adapters_root: Path, **kwargs: Any) -> None:
        self.adapters_root = adapters_root
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug("adapter-https-server: " + format, *args)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/health":
            body = b'{"ok":true}'
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        target = safe_join(self.adapters_root, path.lstrip("/"))
        if target is None or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "not found")
            return
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(target.stat().st_size))
            self.end_headers()
            with target.open("rb") as f:
                while chunk := f.read(CHUNK_BYTES):
                    self.wfile.write(chunk)
        except BrokenPipeError:
            pass
        except Exception:  # noqa: BLE001
            logger.exception("failed serving %s", target)


class AdapterHTTPSServer:
    """In-process TLS HTTP server exposing ``<adapters_root>/v<N>/<file>``."""

    def __init__(self, host: str, port: int, adapters_root: Path, cert_path: Path, key_path: Path) -> None:
        self.host = host
        self.adapters_root = Path(adapters_root)
        self.adapters_root.mkdir(parents=True, exist_ok=True)
        handler = partial(_AdapterServerHandler, adapters_root=self.adapters_root)
        self._httpd = ThreadingHTTPServer((self.host, int(port)), handler)
        self._httpd.daemon_threads = True
        self._httpd.socket = make_server_ssl_context(cert_path, key_path).wrap_socket(
            self._httpd.socket, server_side=True,
        )
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="grpo-adapter-https", daemon=True)

    @property
    def base_url(self) -> str:
        return f"https://{self.host}:{self.port}"

    def start(self) -> None:
        self._thread.start()
        logger.info("adapter HTTPS server listening at %s (root=%s)", self.base_url, self.adapters_root)

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)
        logger.info("adapter HTTPS server stopped")


def pull_version_over_https(
    *,
    base_url: str,
    version: int,
    files: list[dict[str, Any]],
    versions_root: Path,
    ca_cert: Path,
    keep_versions: int,
    timeout_s: float = 60.0,
) -> tuple[Path, float, int]:
    """Download ``v<version>`` atomically over verified TLS and prune old dirs."""
    t0 = time.perf_counter()
    versions_root.mkdir(parents=True, exist_ok=True)
    final_dir = versions_root / f"v{version}"
    stage_dir = versions_root / f".staging_v{version}_{os.getpid()}_{threading.get_ident()}"
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    ssl_ctx = make_client_ssl_context(ca_cert)
    total_bytes = 0
    try:
        for item in files:
            name = str(item["name"])
            if "/" in name or ".." in name or name.startswith("."):
                raise ValueError(f"invalid filename in manifest: {name!r}")
            url = f"{base_url.rstrip('/')}/v{version}/{name}"
            h = hashlib.sha256()
            with urllib.request.urlopen(url, context=ssl_ctx, timeout=timeout_s) as resp, (stage_dir / name).open("wb") as out:
                while chunk := resp.read(CHUNK_BYTES):
                    out.write(chunk)
                    h.update(chunk)
                    total_bytes += len(chunk)
            expected = item.get("sha256")
            if expected and h.hexdigest() != expected:
                raise ValueError(f"sha256 mismatch for {name}")
        shutil.rmtree(final_dir, ignore_errors=True)
        os.replace(stage_dir, final_dir)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    prune_versions(versions_root, keep_versions, active_version=version)
    return final_dir, time.perf_counter() - t0, total_bytes


class AgentHandler(BaseHTTPRequestHandler):
    def __init__(self, *args: Any, versions_root: Path, ca_cert: Path, **kwargs: Any) -> None:
        self.versions_root = versions_root
        self.ca_cert = ca_cert
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug("adapter-agent: " + format, *args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] == "/health":
            self._send_json(HTTPStatus.OK, {"ok": True, "versions_root": str(self.versions_root)})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] != "/sync":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            final_dir, pull_s, nbytes = pull_version_over_https(
                base_url=str(payload["base_url"]),
                version=int(payload["version"]),
                files=list(payload["files"]),
                versions_root=self.versions_root,
                ca_cert=self.ca_cert,
                keep_versions=int(payload.get("keep_versions", 3)),
            )
            logger.info("pulled v%d (%.1f MB) in %.3fs", int(payload["version"]), nbytes / 1e6, pull_s)
            self._send_json(HTTPStatus.OK, {"ok": True, "path": str(final_dir), "pull_s": round(pull_s, 4), "bytes": nbytes})
        except Exception as e:  # noqa: BLE001
            logger.exception("sync request failed: %s", e)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(e)})


def trigger_agent_sync(
    *,
    agent_url: str,
    version: int,
    base_url: str,
    files: list[dict[str, Any]],
    ca_cert: Path,
    keep_versions: int = 3,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """POST ``/sync`` to a worker HTTPS pull agent."""
    body = json.dumps({"version": int(version), "base_url": base_url, "files": files, "keep_versions": int(keep_versions)}).encode("utf-8")
    req = urllib.request.Request(f"{agent_url.rstrip('/')}/sync", data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, context=make_client_ssl_context(ca_cert), timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"adapter agent {agent_url}/sync HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}") from e


def run_adapter_agent(*, host: str, port: int, versions_root: Path, cert_path: Path, key_path: Path, ca_cert: Path) -> None:
    """Serve the worker pull agent until interrupted."""
    versions_root = Path(versions_root).expanduser().resolve()
    versions_root.mkdir(parents=True, exist_ok=True)
    httpd = ThreadingHTTPServer((host, int(port)), partial(AgentHandler, versions_root=versions_root, ca_cert=Path(ca_cert)))
    httpd.daemon_threads = True
    httpd.socket = make_server_ssl_context(Path(cert_path), Path(key_path)).wrap_socket(httpd.socket, server_side=True)
    logger.info("adapter HTTPS agent listening at https://%s:%d (root=%s)", host, port, versions_root)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="HTTPS LoRA adapter pull agent")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--versions-root", type=Path, required=True)
    p.add_argument("--cert", type=Path, required=True)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--ca-cert", type=Path, default=None)
    args = p.parse_args()
    run_adapter_agent(
        host=args.host, port=args.port, versions_root=args.versions_root,
        cert_path=args.cert, key_path=args.key, ca_cert=args.ca_cert or args.cert,
    )


__all__ = [
    "AdapterHTTPSServer", "AgentHandler", "CHUNK_BYTES", "build_manifest", "ensure_tls_cert",
    "make_client_ssl_context", "make_server_ssl_context", "prune_versions",
    "pull_version_over_https", "run_adapter_agent", "safe_join", "sha256_file", "trigger_agent_sync",
]


if __name__ == "__main__":
    main()
