#!/usr/bin/env bash
# Queue SmolLM2 GRPO LoRA k=0 when mini1/mini2/mini3 are idle.
# Trainer: mini1 · Worker: mini3. Seeds worker adapter from SFT LoRA k=0 if present.
#
#   tmux new-session -d -s wait-grpo-lora-k0 'bash scripts/queue_grpo_lora_k0.sh'
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${CONFIG:-configs/grpo_lora_k0.yaml}"
OUT_DIR="${OUT_DIR:-outputs/grpo-lora-gsm8k-k0}"
SFT_LORA="${SFT_LORA:-outputs/sft-lora-gsm8k-full/final}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-128}"
LORA_LR_NOTE="2.607024758370766e-4"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
WORKER_HOST="${WORKER_HOST:-mini3}"
WORKER_USER="${WORKER_USER:-yuvrajsingh3}"
MINI2="${MINI2:-mini2}"
ADAPTER_REMOTE="${ADAPTER_REMOTE:-~/grpo_adapters/smollm-lora-k0/grpo}"
TMUX_WAIT="${TMUX_WAIT:-wait-grpo-lora-k0}"
TMUX_WORKER="${TMUX_WORKER:-grpo-worker-smollm-lora-k0}"
TMUX_TRAIN="${TMUX_TRAIN:-grpo-smollm-lora-k0}"
FLAG_DIR="${FLAG_DIR:-outputs/handoff}"
LOG="${LOG:-${FLAG_DIR}/grpo_lora_k0_queue.log}"
POLL_S="${POLL_S:-120}"
mkdir -p "$FLAG_DIR" "$OUT_DIR/adapter_latest"

ts() { date '+%Y-%m-%d %H:%M:%S'; }

# Training / eval tmux on this host (mini1). Exclude our own waiter.
_busy_tmux_local() {
  tmux list-sessions -F '#{session_name}' 2>/dev/null | grep -E \
    '^(sft-|grpo-|eval-|smollm-|gemma_|wait-(smollm|gemma|lora|ft|hub)|sft-optuna|smollm-optuna)' \
    | grep -v "^${TMUX_WAIT}$" | grep -v '^grpo-smollm-lora-k0$' | grep -v '^grpo-worker-smollm-lora-k0$' || true
}

_busy_pgrep_local() {
  pgrep -f \
    'run\.sh (sft|grpo|sweep)|optuna_sweep|_(k0|k1|k3)_chain\.sh|lora_kshot_chain|mini2_chain|eval_gsm8k' \
    2>/dev/null || true
}

_busy_remote() {
  local host="$1"
  ssh -o BatchMode=yes -o ConnectTimeout=15 "${host}" bash -s <<'REMOTE' 2>/dev/null || echo BUSY_SSH
set -euo pipefail
_busy=0
if tmux list-sessions -F '#{session_name}' 2>/dev/null | grep -qE \
  '^(sft-|grpo-|eval-|gemma_|wait-|smollm-|sft-optuna|grpo-worker)'; then
  _busy=1
fi
if pgrep -f 'run\.sh (sft|grpo|sweep)|vllm serve|gemma_.*chain|smollm_k0' >/dev/null 2>&1; then
  _busy=1
fi
echo "busy=${_busy}"
REMOTE
}

all_macs_idle() {
  local t p r2 r3
  t="$(_busy_tmux_local)"
  if [[ -n "$t" ]]; then
    echo "mini1_tmux:$t"
    return 1
  fi
  p="$(_busy_pgrep_local)"
  if [[ -n "$p" ]]; then
    echo "mini1_pgrep"
    return 1
  fi
  r2="$(_busy_remote "$MINI2")"
  if [[ "$r2" != "busy=0" ]]; then
    echo "mini2:${r2:-unreachable}"
    return 1
  fi
  r3="$(_busy_remote "$WORKER_HOST")"
  if [[ "$r3" != "busy=0" ]]; then
    echo "mini3:${r3:-unreachable}"
    return 1
  fi
  return 0
}

echo "[$(ts)] queue GRPO SmolLM LoRA k=0 (lr=${LORA_LR_NOTE} r=${LORA_R} α=${LORA_ALPHA})" | tee "$LOG"

while true; do
  if reason="$(all_macs_idle)"; then
    echo "[$(ts)] all Macs idle — launching GRPO LoRA k=0" | tee -a "$LOG"
    break
  fi
  echo "[$(ts)] waiting (${reason}) …" | tee -a "$LOG"
  sleep "$POLL_S"
done

ADAPTER_LOCAL="${OUT_DIR}/adapter_latest"
if [[ -f "${SFT_LORA}/adapter_config.json" ]]; then
  echo "[$(ts)] seed adapter from SFT LoRA: ${SFT_LORA}" | tee -a "$LOG"
  rsync -a --delete "${SFT_LORA}/" "${ADAPTER_LOCAL}/"
else
  echo "[$(ts)] WARN: no ${SFT_LORA}/adapter_config.json — fresh LoRA r=${LORA_R} α=${LORA_ALPHA}" | tee -a "$LOG"
  uv run python - <<PY 2>&1 | tee -a "$LOG"
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

out = Path("${ADAPTER_LOCAL}")
out.mkdir(parents=True, exist_ok=True)
dtype = torch.bfloat16 if torch.backends.mps.is_available() else torch.float32
base = AutoModelForCausalLM.from_pretrained(
    "${MODEL}", torch_dtype=dtype, trust_remote_code=True, device_map="cpu"
)
peft = get_peft_model(
    base,
    LoraConfig(
        r=${LORA_R}, lora_alpha=${LORA_ALPHA}, lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        task_type="CAUSAL_LM", bias="none",
    ),
)
peft.save_pretrained(out)
print("seeded", out)
PY
fi

echo "[$(ts)] rsync adapter → ${WORKER_USER}@${WORKER_HOST}:${ADAPTER_REMOTE}" | tee -a "$LOG"
ssh "${WORKER_USER}@${WORKER_HOST}" "mkdir -p ${ADAPTER_REMOTE}"
rsync -az --delete "${ADAPTER_LOCAL}/" "${WORKER_USER}@${WORKER_HOST}:${ADAPTER_REMOTE}/"

echo "[$(ts)] start vllm worker tmux ${TMUX_WORKER} on ${WORKER_HOST}" | tee -a "$LOG"
ssh "${WORKER_USER}@${WORKER_HOST}" "bash -s" <<REMOTE | tee -a "$LOG"
set -euo pipefail
tmux kill-session -t '${TMUX_WORKER}' 2>/dev/null || true
mkdir -p ${ADAPTER_REMOTE}
source "\$HOME/.venv-vllm-metal/bin/activate"
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1
tmux new-session -d -s '${TMUX_WORKER}' \
  "source \$HOME/.venv-vllm-metal/bin/activate; \
   export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1; \
   exec vllm serve '${MODEL}' --host 0.0.0.0 --port 8080 --dtype bfloat16 \
     --enable-lora --lora-modules grpo=${ADAPTER_REMOTE} --max-lora-rank 32 \
     --gpu-memory-utilization 0.9 2>&1 | tee \$HOME/grpo_adapters/smollm-lora-k0/worker.log"
echo worker_started
REMOTE

echo "[$(ts)] waiting for http://10.10.0.3:8080/health" | tee -a "$LOG"
for i in $(seq 1 120); do
  if curl -sf -m 2 http://10.10.0.3:8080/health >/dev/null 2>&1; then
    echo "[$(ts)] worker healthy after ${i} attempts" | tee -a "$LOG"
    break
  fi
  sleep 2
  if (( i == 120 )); then
    echo "[$(ts)] ERROR: worker health timeout" | tee -a "$LOG"
    exit 1
  fi
done

tmux kill-session -t "$TMUX_TRAIN" 2>/dev/null || true
tmux new-session -d -s "$TMUX_TRAIN" \
  "cd '${ROOT}' && \
   export SKIP_LOGIN_CHECK=1 SKIP_TRACKIO_DASH=1 \
     PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 && \
   CONFIG='${CONFIG}' ./run.sh grpo 2>&1 | tee '${OUT_DIR}/train_console.log'"

date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/grpo_lora_k0_started"
echo "[$(ts)] armed — trainer: tmux attach -t ${TMUX_TRAIN}" | tee -a "$LOG"