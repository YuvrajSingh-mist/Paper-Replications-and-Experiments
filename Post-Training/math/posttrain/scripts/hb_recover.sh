#!/usr/bin/env bash
# Re-arm dead Mathy tmux jobs + keep monitor-posttrain alive.
#   tmux new -d -s hb-recover 'bash scripts/hb_recover.sh'
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
POLL_S="${POLL_S:-180}"
REMOTE2="${REMOTE2:-mini2}"
REMOTE3="${REMOTE3:-mini3}"
LOG="${LOG:-outputs/handoff/hb_recover.log}"
mkdir -p outputs/handoff

ts() { date -u +'%Y-%m-%dT%H:%M:%SZ'; }
log() { echo "[$(ts)] $*" | tee -a "$LOG"; }

log "hb-recover start POLL_S=${POLL_S}"

while true; do
  # --- mini1 LoRA k1 eval ---
  done1=0
  for s in 7 42 1234; do
    find "outputs/lm_eval/mathy-sft-lora-k1-gsm8k-k1-3seeds/gsm8k-k1-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q . && done1=$((done1 + 1)) || true
  done
  if [[ "$done1" -lt 3 ]] && ! tmux has-session -t wait-lora-k1 2>/dev/null; then
    log "REARM wait-lora-k1 (shards ${done1}/3)"
    tmux new-session -d -s wait-lora-k1 bash -lc "
      export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
      cd '${ROOT}'
      export SKIP_LOGIN_CHECK=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
      MODEL=outputs/sft-lora-gsm8k-full-k1/final OUT_ROOT=outputs/lm_eval/mathy-sft-lora-k1-gsm8k-k1-3seeds \
        KS=1 SEEDS='7 42 1234' DTYPE=float16 ./scripts/eval_gsm8k_ksweep_seeds.sh
      echo EXIT:\$?; echo DONE:\$(date)
    "
  fi

  # --- mini2 LoRA k3 ---
  ssh -o BatchMode=yes -o ConnectTimeout=12 "$REMOTE2" "bash -s" <<'R2' | tee -a "$LOG" || log "WARN mini2 ssh failed"
set +e
R="$HOME/Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain"
cd "$R" || exit 0
TS=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
final=0
[[ -f outputs/sft-lora-gsm8k-full-k3/final/adapter_config.json || -f outputs/sft-lora-gsm8k-full-k3/final/config.json ]] && final=1
if [[ "$final" -eq 0 ]] && ! tmux has-session -t sft-lora-full-k3 2>/dev/null; then
  echo "[$TS] REARM sft-lora-full-k3"
  tmux new-session -d -s sft-lora-full-k3 bash -lc "
    export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
    cd '$R'
    export SKIP_LOGIN_CHECK=1 SKIP_TRACKIO_DASH=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
    CONFIG=outputs/handoff/sft_lora_k3_train.yaml ./run.sh sft --resume 2>&1 | tee -a outputs/sft-lora-gsm8k-full-k3/train_console.log
    echo EXIT:\$?; echo DONE:\$(date)
  "
fi
if ! tmux has-session -t wait-lora-k3 2>/dev/null; then
  echo "[$TS] REARM wait-lora-k3"
  tmux new-session -d -s wait-lora-k3 bash -lc "
    export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
    cd '$R'
    K=3 MAX_LENGTH=2048 EVAL_K=3 STAGE=eval DTYPE=float16 bash scripts/lora_kshot_chain.sh 2>&1 | tee -a outputs/optuna/lora_chain_eval_k3.log
  "
fi
echo "[$TS] mini2 ok final=$final"
R2

  # --- mini3 Gemma ---
  ssh -o BatchMode=yes -o ConnectTimeout=12 "$REMOTE3" "bash -s" <<'R3' | tee -a "$LOG" || log "WARN mini3 ssh failed"
set +e
R="$HOME/Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain"
cd "$R" || exit 0
TS=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
root=outputs/lm_eval/gemma-3-270m-it-reasoning-gsm8k-k0-1-3-5-3seeds
done=0
for k in 0 1 3 5; do
  for s in 7 42 1234; do
    find "$root/gsm8k-k${k}-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q . && done=$((done + 1)) || true
  done
done
if [[ "$done" -lt 12 ]] && ! tmux has-session -t gemma-base-k015 2>/dev/null; then
  echo "[$TS] REARM gemma-base-k015 (shards $done/12)"
  tmux new-session -d -s gemma-base-k015 bash -lc "
    export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
    cd '$R'
    export SKIP_LOGIN_CHECK=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
    MODEL=\$HOME/models/gemma-3-270m-it OUT_ROOT=outputs/lm_eval/gemma-3-270m-it-reasoning-gsm8k-k0-1-3-5-3seeds \
      KS='0 1 3 5' SEEDS='7 42 1234' DTYPE=bfloat16 ./scripts/eval_gsm8k_ksweep_seeds.sh
    echo EXIT:\$?
    uv run python scripts/lib/summarize_gsm8k_ksweep.py --root outputs/lm_eval/gemma-3-270m-it-reasoning-gsm8k-k0-1-3-5-3seeds --model \$HOME/models/gemma-3-270m-it || true
  "
fi
if ! tmux has-session -t wait-gemma-k0 2>/dev/null; then
  echo "[$TS] REARM wait-gemma-k0"
  tmux new-session -d -s wait-gemma-k0 bash -lc "
    export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
    cd '$R'
    STAGE=all bash scripts/gemma_k0_chain.sh 2>&1 | tee -a outputs/handoff/gemma_k0_chain.log
  "
fi
echo "[$TS] mini3 ok shards=$done/12"
R3

  if ! tmux has-session -t monitor-posttrain 2>/dev/null; then
    log "REARM monitor-posttrain"
    tmux new-session -d -s monitor-posttrain bash -lc "cd '${ROOT}'; POLL_S=180 bash scripts/monitor_all_posttrain.sh"
  fi

  log "recover-tick ok (m1 shards ${done1}/3)"
  sleep "$POLL_S"
done
