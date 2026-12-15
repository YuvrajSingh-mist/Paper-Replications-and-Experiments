#!/usr/bin/env bash
# Gemma LoRA k=1 — thin wrapper (fresh Optuna; does not reuse k=0/k=3 best.json).
#   FORCE_FRESH_OPTUNA=1 STAGE=all bash scripts/gemma_lora_k1_chain.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export K=1 EVAL_K=1 MAX_LENGTH="${MAX_LENGTH:-1024}"
exec bash scripts/gemma_lora_k3_chain.sh "$@"
