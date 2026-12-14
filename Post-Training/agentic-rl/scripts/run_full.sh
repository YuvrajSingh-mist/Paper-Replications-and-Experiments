#!/usr/bin/env bash
# Full Wordle recipe on MPS: SFT warmup → GRPO (OpenEnv + TRL official path).
# See WORKLOG / TRL #7932 / OpenEnv Wordle tutorial.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export TRL_EXPERIMENTAL_SILENCE=1

SFT_OUT="${SFT_OUT:-outputs/sft-wordle-smollm2-360m}"
GRPO_OUT="${GRPO_OUT:-outputs/grpo-wordle-smollm2-360m}"
mkdir -p "$SFT_OUT" "$GRPO_OUT" outputs/full-run

echo "==> [1/2] SFT warmup on openenv/wordle-tool-calls-sft"
uv run sft --config configs/sft_wordle.yaml --output-dir "$SFT_OUT" \
  2>&1 | tee outputs/full-run/sft_console.log

test -f "$SFT_OUT/final/adapter_config.json" -o -f "$SFT_OUT/final/config.json"

echo "==> [2/2] GRPO against OpenEnv Wordle Space"
uv run grpo --config configs/grpo_wordle.yaml \
  --model "$SFT_OUT/final" \
  --output-dir "$GRPO_OUT" \
  2>&1 | tee outputs/full-run/grpo_console.log

echo "==> full run done"
echo "  SFT:  $SFT_OUT/final"
echo "  GRPO: $GRPO_OUT/final"
