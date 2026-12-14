#!/usr/bin/env bash
# Local OpenEnv TermDraw server (for TRL environment_factory).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/envs:${ROOT}/src:${PYTHONPATH:-}"
export MAX_CONCURRENT_ENVS="${MAX_CONCURRENT_ENVS:-16}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
exec uv run --project "${ROOT}/envs/termdraw_env" python -m termdraw_env.server.app --host "$HOST" --port "$PORT"
