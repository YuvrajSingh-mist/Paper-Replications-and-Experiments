#!/usr/bin/env bash
# Gemma LoRA k=0 — structure-floor LoRA (parity with SmolLM LoRA k=0).
# Fresh Optuna (lr+r+α); does not reuse k=1/k=3 best.json.
#   FORCE_FRESH_OPTUNA=1 STAGE=all bash scripts/gemma_lora_k0_chain.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# Same max_length as Gemma full-FT k=0 / SmolLM LoRA k=0.
export K=0 EVAL_K=0 MAX_LENGTH="${MAX_LENGTH:-512}"
exec bash scripts/gemma_lora_k3_chain.sh "$@"
