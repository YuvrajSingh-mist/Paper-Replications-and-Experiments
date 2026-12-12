#!/usr/bin/env bash
# Full-model (or LoRA) GSM8K SFT — reproducible entry (default: configs/sft.yaml).
#
# Always:
#   - exports MPS + Trackio env from the YAML
#   - launches local Trackio dashboard (tmux) if not already up
#   - pins PYTHONHASHSEED to the config seed for repro
#
#   CONFIG=configs/sft.yaml ./run.sh sft
#   CONFIG=configs/sft_lora.yaml ./run.sh sft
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

# Repro: hash seed matches YAML `seed:` (Trainer also gets seed + data_seed).
SEED="$(uv run python - <<PY
import yaml
from pathlib import Path
cfg = yaml.safe_load(Path("${CONFIG_PATH}").read_text()) or {}
print(int(cfg.get("seed", 42)))
PY
)"
export PYTHONHASHSEED="${PYTHONHASHSEED:-$SEED}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

# shellcheck disable=SC1091
source "${ROOT}/scripts/logging/trackio_dash.sh"
TRACKIO_URL="$(trackio_dash_ensure "${TRACKIO_PROJECT}")"
echo "SFT seed=${SEED}  config=${CONFIG_PATH}  trackio=${TRACKIO_URL}" >&2

exec uv run sft --config "${CONFIG_PATH}" "$@"
