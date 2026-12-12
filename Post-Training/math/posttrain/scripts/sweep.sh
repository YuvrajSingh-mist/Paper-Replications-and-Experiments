#!/usr/bin/env bash
# Launch an Optuna sweep YAML (SFT/GRPO/… — stage + search space live in the config).
#   CONFIG=configs/sft_optuna.yaml bash scripts/sweep.sh
#   CONFIG=configs/sft_lora_optuna.yaml bash scripts/sweep.sh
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

# shellcheck disable=SC1091
source "${ROOT}/scripts/logging/trackio_dash.sh"
TRACKIO_URL="$(trackio_dash_ensure "${TRACKIO_PROJECT}")"
echo "Sweep seed=${SEED}  config=${CONFIG_PATH}  trackio=${TRACKIO_URL}" >&2

exec uv run sweep --config "${CONFIG_PATH}" "$@"
