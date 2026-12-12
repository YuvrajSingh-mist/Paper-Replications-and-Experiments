#!/usr/bin/env bash
# After full-FT k=0 × 3-seed eval finishes:
#   1) COMPARE + WORKLOG sync
#   2) full-data LoRA SFT (configs/sft_lora.yaml @ max_length=512 — in-flight recipe)
#   3) LoRA k=0 × 3 seeds eval
#   4) after_lora_k0_eval.sh → Optuna @ max_length=2048 (k=5 prompt ceiling)
#
# Idempotent via flag files under outputs/handoff/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FT_OUT="${FT_OUT:-outputs/lm_eval/mathy-sft-full-gsm8k-k0-5-3seeds}"
LORA_CONFIG="${LORA_CONFIG:-configs/sft_lora.yaml}"
LORA_OUT="${LORA_OUT:-outputs/sft-lora-gsm8k-full}"
LORA_EVAL_OUT="${LORA_EVAL_OUT:-outputs/lm_eval/mathy-sft-lora-gsm8k-k0-5-3seeds}"
FLAG_DIR="${FLAG_DIR:-outputs/handoff}"
mkdir -p "$FLAG_DIR"

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }
_notify() {
  if [[ -x "${HOME}/.local/bin/posttrain-notify" ]]; then
    "${HOME}/.local/bin/posttrain-notify" "$1" "$2" || true
  fi
}

echo "[$(ts)] after_ft_k0_eval: start"

missing=0
for s in 7 42 1234; do
  if ! find "${FT_OUT}/gsm8k-k0-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q .; then
    echo "[$(ts)] MISSING FT shard gsm8k-k0-s${s}" >&2
    missing=1
  fi
done
if [[ "$missing" -ne 0 ]]; then
  echo "[$(ts)] FT k=0 incomplete — abort handoff" >&2
  exit 1
fi

uv run python scripts/summarize_gsm8k_ksweep.py \
  --root "${FT_OUT}" --model outputs/sft-gsm8k-full/final || true
uv run python scripts/sync_worklog_gsm8k_results.py
date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/compare_after_ft_k0"
echo "[$(ts)] COMPARE + WORKLOG H2H synced from FT k=0 shards"

if [[ ! -f "${FLAG_DIR}/lora_sft_started" ]]; then
  if tmux has-session -t sft-lora-full 2>/dev/null; then
    echo "[$(ts)] tmux sft-lora-full already alive — skip launch"
  else
    mkdir -p "${LORA_OUT}"
    tmux new-session -d -s sft-lora-full bash -lc "
      cd '${ROOT}'
      export SKIP_LOGIN_CHECK=1
      CONFIG='${LORA_CONFIG}' ./run.sh sft 2>&1 | tee '${LORA_OUT}/train_console.log'
      echo EXIT:\$?
    "
    date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/lora_sft_started"
    _notify 'LoRA SFT started' "tmux sft-lora-full · ${LORA_CONFIG}"
    echo "[$(ts)] launched tmux sft-lora-full"
  fi
else
  echo "[$(ts)] LoRA SFT already flagged started"
fi

echo "[$(ts)] waiting for ${LORA_OUT}/final …"
while true; do
  if [[ -f "${LORA_OUT}/final/adapter_config.json" ]] || [[ -f "${LORA_OUT}/final/config.json" ]]; then
    break
  fi
  if ! tmux has-session -t sft-lora-full 2>/dev/null; then
    if [[ -f "${LORA_OUT}/final/adapter_config.json" ]] || [[ -f "${LORA_OUT}/final/config.json" ]]; then
      break
    fi
    echo "[$(ts)] sft-lora-full dead without final/ — abort" >&2
    exit 1
  fi
  sleep 120
done
date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/lora_sft_done"
_notify 'LoRA SFT done' "${LORA_OUT}/final ready"

if [[ ! -f "${FLAG_DIR}/lora_k0_eval_started" ]]; then
  if ! tmux has-session -t eval-sft-lora 2>/dev/null; then
    tmux new-session -d -s eval-sft-lora bash -lc "
      cd '${ROOT}'
      MODEL='${LORA_OUT}/final' OUT_ROOT='${LORA_EVAL_OUT}' KS=0 SEEDS='7 42 1234' \
        ./scripts/eval_gsm8k_ksweep_seeds.sh
      echo EXIT:\$?
    "
  fi
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/lora_k0_eval_started"
  _notify 'LoRA k=0 eval' "tmux eval-sft-lora"
  echo "[$(ts)] launched tmux eval-sft-lora (k=0 × 3 seeds)"
fi

echo "[$(ts)] waiting for LoRA k=0 shards …"
while true; do
  all=1
  for s in 7 42 1234; do
    if ! find "${LORA_EVAL_OUT}/gsm8k-k0-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q .; then
      all=0
      break
    fi
  done
  if [[ "$all" -eq 1 ]]; then
    break
  fi
  if ! tmux has-session -t eval-sft-lora 2>/dev/null; then
    all=1
    for s in 7 42 1234; do
      if ! find "${LORA_EVAL_OUT}/gsm8k-k0-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q .; then
        echo "[$(ts)] eval-sft-lora dead; missing s${s}" >&2
        exit 1
      fi
    done
    break
  fi
  sleep 120
done

bash scripts/after_lora_k0_eval.sh
echo "[$(ts)] after_ft_k0_eval: done"
