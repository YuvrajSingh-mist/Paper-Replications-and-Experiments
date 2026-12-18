#!/usr/bin/env bash
# Optuna sweep (stage + search space in YAML).
#   CONFIG=configs/sft_optuna.yaml ./run.sh sweep
#   CONFIG=configs/sft_optuna.yaml ./run.sh sweep --lora
# Next-run (no YAML fork): pass flags through to optuna_sweep, e.g.
#   CONFIG=configs/sft_optuna.yaml ./run.sh sweep --num-fewshot 5 --auto-study-paths
# Live parallel studies: use separate CONFIG or --study-tag so .db paths differ.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.0}"
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"

CONFIG_PATH="${CONFIG:-configs/sft_optuna.yaml}"
CHECK_FLAG="--check"
if [[ "${SKIP_LOGIN_CHECK:-0}" == "1" ]]; then
  CHECK_FLAG=""
fi

set -a
# shellcheck disable=SC1091
source <(uv run python -m common.logging.tracking "${CONFIG_PATH}" --mode optuna ${CHECK_FLAG})
set +a

SEED="$(uv run python - <<PY
import yaml
from pathlib import Path
cfg = yaml.safe_load(Path("${CONFIG_PATH}").read_text()) or {}
print(int((cfg.get("study") or {}).get("seed", cfg.get("seed", 42))))
PY
)"
export PYTHONHASHSEED="${PYTHONHASHSEED:-$SEED}"

TRACKIO_HOST="${TRACKIO_HOST:-127.0.0.1}"
TRACKIO_PORT="${TRACKIO_PORT:-7860}"
TRACKIO_URL="http://${TRACKIO_HOST}:${TRACKIO_PORT}/?project=${TRACKIO_PROJECT:-mathy-sft-optuna}"
if [[ "${SKIP_TRACKIO_DASH:-0}" != "1" ]]; then
  if ! curl -sf --max-time 2 "http://${TRACKIO_HOST}:${TRACKIO_PORT}/" >/dev/null 2>&1; then
    if command -v tmux >/dev/null 2>&1; then
      tmux kill-session -t trackio 2>/dev/null || true
      tmux new-session -d -s trackio \
        "cd '${ROOT}' && uv run trackio show --project '${TRACKIO_PROJECT:-mathy-sft-optuna}' --host '${TRACKIO_HOST}'"
      for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do
        curl -sf --max-time 2 "http://${TRACKIO_HOST}:${TRACKIO_PORT}/" >/dev/null 2>&1 && break
        sleep 1
      done
    fi
  fi
  echo "Trackio → ${TRACKIO_URL}" >&2
fi

echo "Sweep seed=${SEED}  config=${CONFIG_PATH}" >&2
exec uv run sweep --config "${CONFIG_PATH}" "$@"
