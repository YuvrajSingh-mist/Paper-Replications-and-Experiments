#!/usr/bin/env bash
# Wait until live Optunas finish, then unify configs + queue mini1 full-FT for FT_K.
# Default FT_K=2. Active FT arms: k=3 (mini2) and k=2 (mini1). k=4/k=5 FT dropped.
#
#   bash scripts/queue_config_unify.sh
#   FT_K=4 tmux new -d -s queue-config-unify '…'
#
# Env:
#   FT_K=4 (mini1 study + full-FT chain)
#   REQUIRE_BEST=1 — wait for best.json (mini2 k=3 + mini1 k=$FT_K)
#   SYNC=1  POLL_S=120  QUEUE_FT=1
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FT_K="${FT_K:-4}"
REQUIRE_BEST="${REQUIRE_BEST:-1}"
SYNC="${SYNC:-1}"
POLL_S="${POLL_S:-120}"
QUEUE_FT="${QUEUE_FT:-1}"
REMOTE="${REMOTE:-mini2}"
FLAG_DIR="${FLAG_DIR:-outputs/handoff}"
LOG="${LOG:-${FLAG_DIR}/queue_config_unify.log}"
DONE="${FLAG_DIR}/config_unify_done"
mkdir -p "$FLAG_DIR"

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }
log() { echo "[$(ts)] $*" | tee -a "$LOG"; }

if [[ -f "$DONE" && "${FORCE:-0}" != "1" ]]; then
  log "already done ($DONE) — set FORCE=1 to re-run"
  exit 0
fi

mini1_optuna_busy() {
  tmux has-session -t "sft-optuna-k${FT_K}" 2>/dev/null \
    || tmux has-session -t sft-optuna-k5 2>/dev/null \
    || tmux has-session -t sft-optuna-k4 2>/dev/null \
    || tmux has-session -t sft-optuna-k3 2>/dev/null \
    || pgrep -fq "sft_optuna_k${FT_K}|sft_optuna_k5|num_fewshot.*=.*${FT_K}" 2>/dev/null
}

mini2_optuna_busy() {
  ssh -o BatchMode=yes -o ConnectTimeout=15 "$REMOTE" \
    'tmux has-session -t sft-optuna-k3 2>/dev/null \
      || tmux has-session -t sft-optuna-k4 2>/dev/null \
      || tmux has-session -t sft-optuna-k5 2>/dev/null' \
    >/dev/null 2>&1
}

bests_ready() {
  [[ "${REQUIRE_BEST}" != "1" ]] && return 0
  local local_best="${ROOT}/outputs/optuna/sft-gsm8k-lr-k${FT_K}/best.json"
  [[ -f "$local_best" ]] || return 1
  ssh -o BatchMode=yes -o ConnectTimeout=15 "$REMOTE" \
    "test -f \$HOME/Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain/outputs/optuna/sft-gsm8k-lr-k3/best.json" \
    >/dev/null 2>&1
}

log "queued config unify — wait mini2 k=3 + mini1 k=${FT_K} (poll ${POLL_S}s)"
echo "queued $(ts) FT_K=${FT_K}" >"${FLAG_DIR}/queue_config_unify_started"

while true; do
  busy1=0
  busy2=0
  mini1_optuna_busy && busy1=1
  mini2_optuna_busy && busy2=1
  if [[ "$busy1" -eq 0 && "$busy2" -eq 0 ]]; then
    if bests_ready; then
      log "gates clear (no optuna tmux; best.json ok) — unifying"
      break
    fi
    log "optuna tmux gone but best.json not ready yet — waiting (need k${FT_K} + mini2 k3)"
  else
    log "waiting (mini1_busy=${busy1} mini2_busy=${busy2} FT_K=${FT_K})"
  fi
  sleep "$POLL_S"
done

log "running unify_sft_configs.py"
uv run python scripts/lib/unify_sft_configs.py 2>&1 | tee -a "$LOG"

if grep -q 'sft_lora.yaml' scripts/train_sft.sh 2>/dev/null; then
  perl -i -pe 's/#   CONFIG=configs\/sft_lora.yaml \.\/run.sh sft/#   LORA=1 or set lora.enabled in configs\/sft.yaml; .\/run.sh sft/' \
    scripts/train_sft.sh || true
fi

if [[ "$SYNC" == "1" ]]; then
  log "sync_minis.sh"
  bash scripts/sync_minis.sh 2>&1 | tee -a "$LOG"
fi

log "config unify complete → $DONE"
date -u +'%Y-%m-%dT%H:%M:%SZ' | tee "$DONE" >/dev/null

if [[ "$QUEUE_FT" == "1" ]]; then
  BEST="${ROOT}/outputs/optuna/sft-gsm8k-lr-k${FT_K}/best.json"
  if [[ ! -f "$BEST" ]]; then
    log "warn: missing $BEST — skip k=${FT_K} full-FT queue"
  elif [[ -f "${FLAG_DIR}/ft_k${FT_K}_sft_started" ]]; then
    log "k=${FT_K} full-FT already flagged — skip"
  else
    log "launching mini1 k=${FT_K} full-FT chain (Optuna best → SFT → lm_eval k=${FT_K}×3seeds)"
    tmux kill-session -t "chain-ft-k${FT_K}" 2>/dev/null || true
    tmux new-session -d -s "chain-ft-k${FT_K}" bash -lc "
      export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
      cd '${ROOT}'
      export SKIP_LOGIN_CHECK=1
      K=${FT_K} FEWSHOT_SEED=7 MAX_LENGTH=2048 EVAL_K=${FT_K} \
        bash scripts/mini2_chain.sh 2>&1 | tee outputs/optuna/mini1_chain_k${FT_K}.log
      echo EXIT:\$?
    "
    date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/ft_k${FT_K}_full_ft_queued"
    log "queued tmux chain-ft-k${FT_K}"
  fi
fi
