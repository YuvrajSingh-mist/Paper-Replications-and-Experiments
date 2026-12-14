#!/usr/bin/env bash
# TermDraw OpenEnv + TRL GRPO direct from SmolLM2-360M-Instruct (no SFT).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
mkdir -p outputs/full-run
./scripts/train_grpo.sh --model HuggingFaceTB/SmolLM2-360M-Instruct 2>&1 | tee outputs/full-run/grpo.log
echo "full run done"
