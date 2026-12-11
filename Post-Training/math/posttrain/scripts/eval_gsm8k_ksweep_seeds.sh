#!/usr/bin/env bash
# GSM8K k=1..5 × few-shot seeds; hands off to after_ksweep.sh when done.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

[[ -d .venv ]] || { echo "missing .venv — run: ./setup.sh" >&2; exit 1; }

MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
safe_name="$(basename "${MODEL%/}" | tr '/:' '__')"
OUT_ROOT="${OUT_ROOT:-outputs/lm_eval/${safe_name}-reasoning-gsm8k-k1-5-3seeds}"
SEEDS=(${SEEDS:-7 42 1234})
KS=(${KS:-1 2 3 4 5})
BATCH="${BATCH:-32}"
MAX_GEN="${MAX_GEN:-1024}"

export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p "${OUT_ROOT}"
LOG="${OUT_ROOT}/ksweep_3seeds.log"

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

{
  echo "[$(ts)] start MODEL=${MODEL} OUT_ROOT=${OUT_ROOT} seeds=${SEEDS[*]} ks=${KS[*]} batch=${BATCH} max_gen=${MAX_GEN}"
  for k in "${KS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      shard="gsm8k-k${k}-s${seed}"
      out="${OUT_ROOT}/${shard}"
      if [[ -n "$(find "${out}" -name 'answers_gsm8k.json' 2>/dev/null | head -1)" ]]; then
        echo "[$(ts)] SKIP ${shard} (answers already present)"
        continue
      fi
      echo "======== ${shard} OUT=${out} ========"
      TASKS=gsm8k OUT="${out}" ./scripts/evals.sh "${MODEL}" \
        --num-fewshot "${k}" \
        --fewshot-seed "${seed}" \
        --batch-size "${BATCH}" \
        --log-samples \
        --max-gen-toks "${MAX_GEN}"
      echo "======== ${shard} EXIT:$? ========"
    done
  done
  echo "[$(ts)] all shards done; aggregating + HF upload + Optuna handoff"
  OUT_ROOT="${OUT_ROOT}" bash scripts/after_ksweep.sh
  echo "[$(ts)] finished"
} 2>&1 | tee -a "${LOG}"
