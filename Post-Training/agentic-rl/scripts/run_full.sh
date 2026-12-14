#!/usr/bin/env bash
# TermDraw single-turn: SFT → GRPO
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
mkdir -p outputs/full-run
./scripts/train_sft.sh 2>&1 | tee outputs/full-run/sft.log
./scripts/train_grpo.sh --model outputs/sft-termdraw-smollm2-360m/final 2>&1 | tee outputs/full-run/grpo.log
echo "full run done"
