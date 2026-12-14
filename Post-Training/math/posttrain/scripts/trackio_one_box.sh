#!/usr/bin/env bash
# One Trackio server on this machine (mini1). Periodically merges mini2 DBs in.
#   bash scripts/trackio_one_box.sh          # start/restart dash + syncer
#   bash scripts/trackio_one_box.sh once     # merge once, no dash restart
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
MODE="${1:-start}"
# 0.0.0.0 so Tailscale / LAN can reach the dash (not only localhost).
HOST="${TRACKIO_HOST:-0.0.0.0}"
PORT="${TRACKIO_PORT:-7860}"
REMOTE="${TRACKIO_REMOTE:-mini2}"
INTERVAL="${TRACKIO_SYNC_SECS:-120}"
TMUX_DASH="${TMUX_TRACKIO:-trackio}"
TMUX_SYNC="${TMUX_TRACKIO_SYNC:-trackio-sync}"
PY="${ROOT}/.venv/bin/python"

merge_once() {
  "$PY" scripts/merge_trackio_from_mini2.py --remote "$REMOTE"
}

if [[ "$MODE" == "once" ]]; then
  merge_once
  exit 0
fi

echo "[trackio-one-box] merge from ${REMOTE} …"
merge_once || echo "[warn] initial merge failed (will retry in syncer)"

# Restart dash bound for Tailscale/LAN (replace localhost-only listeners).
LISTEN_ADDR="$(lsof -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | awk 'NR==2{print $9}')"
if [[ -n "$LISTEN_ADDR" && "$LISTEN_ADDR" != *":${PORT}" && "$LISTEN_ADDR" != *"*:${PORT}" && "$LISTEN_ADDR" != *"0.0.0.0:${PORT}" ]]; then
  echo "[trackio-one-box] replacing localhost-only listener on :${PORT}"
  # Kill process holding the port (existing trackio show).
  PID="$(lsof -nP -iTCP:"$PORT" -sTCP:LISTEN -t 2>/dev/null | head -1 || true)"
  [[ -n "${PID:-}" ]] && kill "$PID" 2>/dev/null || true
  sleep 1
fi
if ! lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  tmux kill-session -t "$TMUX_DASH" 2>/dev/null || true
  tmux new-session -d -s "$TMUX_DASH" bash -lc "
    export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
    cd '$ROOT'
    export GRADIO_SERVER_PORT='$PORT' GRADIO_SERVER_NAME='$HOST'
    exec .venv/bin/trackio show --project mathy-sft --host '$HOST'
  "
  echo "[trackio-one-box] started tmux ${TMUX_DASH} on ${HOST}:${PORT}"
else
  echo "[trackio-one-box] :${PORT} already listening (${LISTEN_ADDR:-ok})"
fi

tmux kill-session -t "$TMUX_SYNC" 2>/dev/null || true
tmux new-session -d -s "$TMUX_SYNC" bash -lc "
  export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
  cd '$ROOT'
  echo \"[trackio-sync] every ${INTERVAL}s from ${REMOTE}\"
  while true; do
    $PY scripts/merge_trackio_from_mini2.py --remote '$REMOTE' || true
    sleep '$INTERVAL'
  done
"
echo "[trackio-one-box] syncer tmux ${TMUX_SYNC} every ${INTERVAL}s"
# Default overlay = k0 + k1 + k3 full-FT only (no leftover max2048).
FT_RUNS='sft-full-gsm8k-lr1.58e-4,sft-full-gsm8k-k1-seed7-lr1.58e-04,sft-full-gsm8k-k3-seed7-lr2.91e-04'
FT_URL="http://100.78.120.114:${PORT}/?project=mathy-sft&runs=$(python3 -c "import urllib.parse; print(urllib.parse.quote('${FT_RUNS}'))")&metrics=train%2Floss%2Ceval%2Floss"
echo "Open ${FT_URL}"
echo "Flipper http://100.78.120.114:8790  · Projects: mathy-sft · mathy-sft-optuna · mathy-sft-lora · mathy-sft-lora-optuna"
