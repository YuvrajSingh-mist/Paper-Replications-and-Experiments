#!/usr/bin/env bash
# GRPO train (default: configs/grpo.yaml). Trackio via tracking.backend.
#   CONFIG=configs/grpo.yaml ./run.sh grpo
#   CONFIG=configs/grpo.yaml ./run.sh grpo --skip-passk
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.0}"
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"

CONFIG_PATH="${CONFIG:-configs/grpo.yaml}"
CHECK_FLAG="--check"
if [[ "${SKIP_LOGIN_CHECK:-0}" == "1" ]]; then
  CHECK_FLAG=""
fi

set -a
# shellcheck disable=SC1091
source <(uv run python -m common.logging.tracking "${CONFIG_PATH}" --mode grpo ${CHECK_FLAG})
set +a

echo "GRPO config=${CONFIG_PATH} TRACKIO_PROJECT=${TRACKIO_PROJECT:-mathy-grpo}" >&2
exec uv run grpo --config "${CONFIG_PATH}" "$@"
