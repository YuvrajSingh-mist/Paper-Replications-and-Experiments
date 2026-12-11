#!/usr/bin/env bash
# Launch an Optuna sweep YAML (SFT/GRPO/… — stage + search space live in the config).
#   CONFIG=configs/sft_optuna.yaml bash scripts/sweep.sh
#   CONFIG=configs/grpo_optuna.yaml bash scripts/sweep.sh   # when wired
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
source <(uv run python scripts/lib/tracking_env.py "${CONFIG_PATH}" --mode optuna ${CHECK_FLAG})
set +a

exec uv run sweep --config "${CONFIG_PATH}" "$@"
