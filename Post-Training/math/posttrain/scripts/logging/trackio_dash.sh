#!/usr/bin/env bash
# Ensure a local Trackio dashboard is up for PROJECT (idempotent).
# Usage: source or bash scripts/logging/trackio_dash.sh [project]
# Env: TRACKIO_HOST, TRACKIO_PORT, TRACKIO_TMUX_SESSION, SKIP_TRACKIO_DASH=1
set -euo pipefail

_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_ROOT="$(cd "${_HERE}/../.." && pwd)"

trackio_dash_ensure() {
  local PROJECT="${1:-${TRACKIO_PROJECT:-mathy-sft}}"
  local HOST="${TRACKIO_HOST:-127.0.0.1}"
  local PORT="${TRACKIO_PORT:-7860}"
  local SESS="${TRACKIO_TMUX_SESSION:-trackio}"
  local URL="http://${HOST}:${PORT}/?project=${PROJECT}"

  if [[ "${SKIP_TRACKIO_DASH:-0}" == "1" ]]; then
    echo "Trackio dash skipped (SKIP_TRACKIO_DASH=1) — project=${PROJECT}" >&2
    return 0
  fi

  if curl -sf --max-time 2 "http://${HOST}:${PORT}/" >/dev/null 2>&1; then
    echo "Trackio already up → ${URL}" >&2
    echo "${URL}"
    return 0
  fi

  if ! command -v tmux >/dev/null 2>&1; then
    echo "tmux not found — start Trackio manually: uv run trackio show --project ${PROJECT}" >&2
    echo "${URL}"
    return 0
  fi

  tmux kill-session -t "${SESS}" 2>/dev/null || true
  tmux new-session -d -s "${SESS}" \
    "cd '${_ROOT}' && uv run trackio show --project '${PROJECT}' --host '${HOST}'"
  local i
  for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
    if curl -sf --max-time 2 "http://${HOST}:${PORT}/" >/dev/null 2>&1; then
      echo "Trackio launched → ${URL}" >&2
      echo "  tmux attach -t ${SESS}   (use Safari/Chrome — Cursor preview cannot reach localhost)" >&2
      echo "${URL}"
      return 0
    fi
    sleep 1
  done
  echo "Trackio start timed out — check: tmux capture-pane -t ${SESS} -p" >&2
  echo "${URL}"
  return 0
}

if [[ "${BASH_SOURCE[0]:-}" == "$0" ]]; then
  trackio_dash_ensure "${1:-}"
fi
