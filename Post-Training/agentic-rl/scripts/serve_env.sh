#!/usr/bin/env bash
# Local OpenEnv TermDraw server (official: uv run --project . server).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${ROOT}/envs/termdraw_env"
cd "$ENV_DIR"
export MAX_CONCURRENT_ENVS="${MAX_CONCURRENT_ENVS:-16}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
# openenv init entrypoint binds 0.0.0.0:8000; override via uvicorn when needed
if [[ "$HOST" != "0.0.0.0" || "$PORT" != "8000" ]]; then
  exec uv run --project . uvicorn server.app:app --host "$HOST" --port "$PORT"
fi
exec uv run --project . server
