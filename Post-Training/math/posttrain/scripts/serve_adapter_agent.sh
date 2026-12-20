#!/usr/bin/env bash
# Start the worker-side HTTPS LoRA adapter pull agent (zero-SSH weight sync).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

HOST="${HOST:-0.0.0.0}"
PORT="${AGENT_PORT:-8091}"
VERSIONS_ROOT="${VERSIONS_ROOT:-$HOME/grpo_adapters/smollm-lora-k0/versions}"
CERT_DIR="${CERT_DIR:-$HOME/grpo_tls}"
PYTHON="${PYTHON:-python3}"

exec env PYTHONPATH="$ROOT/src" "$PYTHON" -m grpo.workers.adapter_https \
  --host "$HOST" \
  --port "$PORT" \
  --versions-root "$VERSIONS_ROOT" \
  --cert "$CERT_DIR/cert.pem" \
  --key "$CERT_DIR/key.pem"
