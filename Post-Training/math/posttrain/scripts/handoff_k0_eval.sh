#!/usr/bin/env bash
# Wait for a checkpoint → GSM8K k=0 × seeds → WORKLOG scores sync.
#   MODEL=outputs/sft-lora-gsm8k-full/final OUT_ROOT=outputs/lm_eval/mathy-sft-lora-gsm8k-k0-5-3seeds \
#     TMUX_TRAIN=sft-lora-full bash scripts/handoff_k0_eval.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:?set MODEL=…/final}"
OUT_ROOT="${OUT_ROOT:?set OUT_ROOT=outputs/lm_eval/…}"
FLAG_DIR="${FLAG_DIR:-outputs/handoff}"
FLAG_PREFIX="${FLAG_PREFIX:-lora}"
TMUX_TRAIN="${TMUX_TRAIN:-}"
TMUX_EVAL="${TMUX_EVAL:-eval-${FLAG_PREFIX}-k0}"
SEEDS="${SEEDS:-7 42 1234}"
KS="${KS:-0}"
mkdir -p "$FLAG_DIR" "$OUT_ROOT"

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

echo "[$(ts)] handoff_k0: waiting for ${MODEL} …"
while true; do
  if [[ -f "${MODEL}/adapter_config.json" ]] || [[ -f "${MODEL}/config.json" ]]; then
    break
  fi
  if [[ -n "$TMUX_TRAIN" ]] && ! tmux has-session -t "$TMUX_TRAIN" 2>/dev/null; then
    if [[ -f "${MODEL}/adapter_config.json" ]] || [[ -f "${MODEL}/config.json" ]]; then
      break
    fi
    echo "[$(ts)] train session dead without final — abort" >&2
    exit 1
  fi
  sleep 120
done

if [[ ! -f "${FLAG_DIR}/${FLAG_PREFIX}_k0_eval_started" ]]; then
  tmux kill-session -t "${TMUX_EVAL}" 2>/dev/null || true
  tmux new-session -d -s "${TMUX_EVAL}" bash -lc "
    cd '${ROOT}'
    export SKIP_LOGIN_CHECK=1 PYTORCH_ENABLE_MPS_FALLBACK=1
    MODEL='${MODEL}' OUT_ROOT='${OUT_ROOT}' KS='${KS}' SEEDS='${SEEDS}' \
      ./scripts/eval_gsm8k_ksweep_seeds.sh
    echo EXIT:\$?
  "
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/${FLAG_PREFIX}_k0_eval_started"
  echo "[$(ts)] launched ${TMUX_EVAL}"
fi

seed_arr=(${SEEDS})
while true; do
  all=1
  for s in "${seed_arr[@]}"; do
    if ! find "${OUT_ROOT}/gsm8k-k${KS}-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q .; then
      all=0
      break
    fi
  done
  [[ "$all" -eq 1 ]] && break
  if ! tmux has-session -t "${TMUX_EVAL}" 2>/dev/null; then
    for s in "${seed_arr[@]}"; do
      if ! find "${OUT_ROOT}/gsm8k-k${KS}-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q .; then
        echo "[$(ts)] eval dead; missing s${s}" >&2
        exit 1
      fi
    done
    break
  fi
  sleep 120
done

uv run python scripts/lib/summarize_gsm8k_ksweep.py --root "${OUT_ROOT}" --model "${MODEL}" || true
uv run python scripts/sync_worklog.py scores
date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/${FLAG_PREFIX}_k0_worklog_synced"
echo "[$(ts)] handoff_k0: WORKLOG synced"
