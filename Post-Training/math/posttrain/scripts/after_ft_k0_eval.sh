#!/usr/bin/env bash
# After full-FT k=0 × 3-seed eval finishes:
#   1) rebuild COMPARE_GSM8K.md from verified shards
#   2) full-data LoRA SFT with Optuna best HPs (configs/sft_lora.yaml)
#   3) on LoRA success → k=0 × 3 seeds eval of best ckpt (final/)
#
# Idempotent via flag files under outputs/.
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

# --- verify FT k=0 shards ---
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

# --- COMPARE + WORKLOG result tables (never leave scores checklist-only) ---
uv run python scripts/summarize_gsm8k_ksweep.py \
  --root "${FT_OUT}" --model outputs/sft-gsm8k-full/final || true
uv run python scripts/sync_worklog_gsm8k_results.py
date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/compare_after_ft_k0"
echo "[$(ts)] COMPARE + WORKLOG H2H synced from FT k=0 shards"

# --- LoRA full-data SFT ---
if [[ ! -f "${FLAG_DIR}/lora_sft_started" ]]; then
  if tmux has-session -t sft-lora-full 2>/dev/null; then
    echo "[$(ts)] tmux sft-lora-full already alive — skip launch"
  else
    mkdir -p "${LORA_OUT}"
    # Partial aborted run left only logs; keep them as evidence, train fresh into same dir.
    tmux new-session -d -s sft-lora-full bash -lc "
      cd '${ROOT}'
      export SKIP_LOGIN_CHECK=1
      CONFIG='${LORA_CONFIG}' ./run.sh sft 2>&1 | tee '${LORA_OUT}/train_console.log'
      echo EXIT:\$?
    "
    date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/lora_sft_started"
    _notify 'LoRA SFT started' "Optuna best lr/r/α · tmux sft-lora-full · ${LORA_CONFIG}"
    echo "[$(ts)] launched tmux sft-lora-full"
  fi
else
  echo "[$(ts)] LoRA SFT already flagged started"
fi

# Wait for LoRA final/ (load_best writes here)
echo "[$(ts)] waiting for ${LORA_OUT}/final …"
while true; do
  if [[ -f "${LORA_OUT}/final/adapter_config.json" ]] || [[ -f "${LORA_OUT}/final/config.json" ]]; then
    # Prefer adapter_config for PEFT; also accept full config if merged.
    break
  fi
  if ! tmux has-session -t sft-lora-full 2>/dev/null; then
    # Session died — check success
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

# --- LoRA k=0 eval ---
if [[ ! -f "${FLAG_DIR}/lora_k0_eval_started" ]]; then
  if tmux has-session -t eval-sft-lora 2>/dev/null; then
    echo "[$(ts)] tmux eval-sft-lora already alive"
  else
    tmux new-session -d -s eval-sft-lora bash -lc "
      cd '${ROOT}'
      MODEL='${LORA_OUT}/final' \
      OUT_ROOT='${LORA_EVAL_OUT}' \
      KS=0 \
      SEEDS='7 42 1234' \
      ./scripts/eval_gsm8k_ksweep_seeds.sh
      ec=\$?
      echo EXIT:\$ec
      if [[ \$ec -eq 0 ]]; then
        uv run python scripts/summarize_gsm8k_ksweep.py \
          --root '${LORA_EVAL_OUT}' --model '${LORA_OUT}/final' || true
        uv run python scripts/sync_worklog_gsm8k_results.py
        date -u +'%Y-%m-%dT%H:%M:%SZ' >'${FLAG_DIR}/lora_k0_worklog_synced'
      fi
      exit \$ec
    "
    date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/lora_k0_eval_started"
    _notify 'LoRA k=0 eval' "tmux eval-sft-lora · ${LORA_EVAL_OUT}"
    echo "[$(ts)] launched tmux eval-sft-lora (k=0 × 3 seeds)"
  fi
fi

echo "[$(ts)] after_ft_k0_eval: handoff complete (LoRA eval may still be running)"
