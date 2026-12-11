#!/usr/bin/env bash
# Full-model GSM8K SFT (default: configs/sft.yaml).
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
source <(uv run python scripts/lib/tracking_env.py "${CONFIG_PATH}" --mode sft ${CHECK_FLAG})
set +a

exec uv run sft --config "${CONFIG_PATH}" "$@"
