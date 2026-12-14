#!/usr/bin/env bash
# Wordle SFT warmup on openenv/wordle-tool-calls-sft (MPS).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.0}"

exec uv run sft --config "${CONFIG:-configs/sft_wordle.yaml}" "$@"
