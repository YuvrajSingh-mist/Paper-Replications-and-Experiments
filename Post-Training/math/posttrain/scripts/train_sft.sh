#!/usr/bin/env bash
# Full-model (or LoRA) GSM8K SFT — reproducible entry (default: configs/sft.yaml).
#
#   CONFIG=configs/sft.yaml ./run.sh sft
#   CONFIG=configs/sft_lora.yaml ./run.sh sft
#
# Sets MPS + Trackio env from YAML, pins PYTHONHASHSEED, and starts a local
# Trackio dashboard in tmux if one is not already listening on :7860.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.0}"
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"

CONFIG_PATH="${CONFIG:-configs/sft.yaml}"
CHECK_FLAG="--check"
if [[ "${SKIP_LOGIN_CHECK:-0}" == "1" ]]; then
  CHECK_FLAG=""
fi

set -a
# shellcheck disable=SC1091
source <(uv run python -m common.logging.tracking "${CONFIG_PATH}" --mode sft ${CHECK_FLAG})
set +a

SEED="$(uv run python - <<PY
import yaml
from pathlib import Path
cfg = yaml.safe_load(Path("${CONFIG_PATH}").read_text()) or {}
print(int(cfg.get("seed", 42)))
PY
)"
export PYTHONHASHSEED="${PYTHONHASHSEED:-$SEED}"

# Local Trackio UI (Safari/Chrome — Cursor preview cannot reach host localhost)
TRACKIO_HOST="${TRACKIO_HOST:-127.0.0.1}"
TRACKIO_PORT="${TRACKIO_PORT:-7860}"
TRACKIO_URL="http://${TRACKIO_HOST}:${TRACKIO_PORT}/?project=${TRACKIO_PROJECT:-mathy-sft}"
if [[ "${SKIP_TRACKIO_DASH:-0}" != "1" ]]; then
  if ! curl -sf --max-time 2 "http://${TRACKIO_HOST}:${TRACKIO_PORT}/" >/dev/null 2>&1; then
    if command -v tmux >/dev/null 2>&1; then
      tmux kill-session -t trackio 2>/dev/null || true
      tmux new-session -d -s trackio \
        "cd '${ROOT}' && uv run trackio show --project '${TRACKIO_PROJECT:-mathy-sft}' --host '${TRACKIO_HOST}'"
      for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do
        curl -sf --max-time 2 "http://${TRACKIO_HOST}:${TRACKIO_PORT}/" >/dev/null 2>&1 && break
        sleep 1
      done
    fi
  fi
  echo "Trackio → ${TRACKIO_URL}" >&2
fi

echo "SFT seed=${SEED}  config=${CONFIG_PATH}" >&2

exec uv run sft --config "${CONFIG_PATH}" "$@"
