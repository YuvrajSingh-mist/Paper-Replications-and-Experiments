#!/usr/bin/env bash
# After LoRA k=0 eval finishes: SUMMARY + WORKLOG sync + Optuna @ max_length=2048.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LORA_OUT="${LORA_OUT:-outputs/sft-lora-gsm8k-full}"
LORA_EVAL_OUT="${LORA_EVAL_OUT:-outputs/lm_eval/mathy-sft-lora-gsm8k-k0-5-3seeds}"
FLAG_DIR="${FLAG_DIR:-outputs/handoff}"
mkdir -p "$FLAG_DIR" outputs/optuna

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

echo "[$(ts)] after_lora_k0_eval: start"

missing=0
for s in 7 42 1234; do
  if ! find "${LORA_EVAL_OUT}/gsm8k-k0-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q .; then
    echo "[$(ts)] MISSING LoRA shard gsm8k-k0-s${s}" >&2
    missing=1
  fi
done
if [[ "$missing" -ne 0 ]]; then
  echo "[$(ts)] LoRA k=0 incomplete — abort" >&2
  exit 1
fi

uv run python scripts/summarize_gsm8k_ksweep.py \
  --root "${LORA_EVAL_OUT}" --model "${LORA_OUT}/final" || true
uv run python scripts/sync_worklog_gsm8k_results.py
date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/lora_k0_worklog_synced"

if [[ -f "${FLAG_DIR}/optuna_max2048_started" ]]; then
  echo "[$(ts)] Optuna max2048 already flagged — skip"
  exit 0
fi

tmux kill-session -t sft-lora-optuna-max2048 2>/dev/null || true
tmux new-session -d -s sft-lora-optuna-max2048 bash -lc "
  cd '${ROOT}'
  export SKIP_LOGIN_CHECK=1
  echo '[$(ts)] LoRA Optuna max2048 start'
  CONFIG=configs/sft_lora_optuna_max2048.yaml ./run.sh sweep 2>&1 | tee outputs/optuna/sft-lora-hpo-max2048-console.log
  echo LORA_OPTUNA_EXIT:\$?
  # Write best into a stamp for WORKLOG
  if [[ -f outputs/optuna/sft-lora-hpo-max2048/best.json ]]; then
    cp outputs/optuna/sft-lora-hpo-max2048/best.json outputs/handoff/lora_optuna_max2048_best.json || true
  fi
  echo '[full-FT] LR Optuna max2048 start'
  CONFIG=configs/sft_optuna_max2048.yaml ./run.sh sweep 2>&1 | tee outputs/optuna/sft-gsm8k-lr-max2048-console.log
  echo FULL_OPTUNA_EXIT:\$?
  if [[ -f outputs/optuna/sft-gsm8k-lr-max2048/best.json ]]; then
    cp outputs/optuna/sft-gsm8k-lr-max2048/best.json outputs/handoff/full_optuna_max2048_best.json || true
  fi
"
date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/optuna_max2048_started"
echo "[$(ts)] launched tmux sft-lora-optuna-max2048 (LoRA lr/r/α → full-FT LR)"
