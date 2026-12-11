#!/usr/bin/env bash
# Run lm-eval via uv: ./scripts/evals.sh <model> [extra flags…]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

[[ -d .venv ]] || { echo "missing .venv — run: ./setup.sh" >&2; exit 1; }

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  cat >&2 <<'EOF'
Usage: ./scripts/evals.sh <model> [extra flags…]
  SUITE=math ./scripts/evals.sh MODEL
  TASKS='gsm8k,ifeval' ./scripts/evals.sh MODEL
  OUT=outputs/lm_eval/my-run ./scripts/evals.sh MODEL
EOF
  exit 0
fi

MODEL="$1"
shift

SUITE="${SUITE:-instruct}"
safe_name="$(basename "${MODEL%/}" | tr '/:' '__')"
OUT="${OUT:-outputs/lm_eval/${safe_name}}"

export PYTORCH_ENABLE_MPS_FALLBACK=1

echo "==> model:  ${MODEL}"
echo "==> suite:  ${SUITE}"
echo "==> output: ${OUT}"

extra=()
if [[ -n "${TASKS:-}" ]]; then
  extra+=(--tasks "${TASKS}")
else
  extra+=(--suite "${SUITE}")
fi

exec uv run eval \
  --config configs/eval.yaml \
  --model "${MODEL}" \
  --output-path "${OUT}" \
  "${extra[@]}" \
  "$@"
