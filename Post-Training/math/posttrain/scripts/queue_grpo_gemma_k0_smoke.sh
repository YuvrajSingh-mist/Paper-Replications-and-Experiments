#!/usr/bin/env bash
# Queue Gemma k=0 GRPO smoke after mini1 LoRA-k3 eval finishes.
# Trainer: mini1 · Worker: mini3 (Thunderbolt). No Optuna.
#
#   tmux new-session -d -s wait-grpo-gemma-k0 'bash scripts/queue_grpo_gemma_k0_smoke.sh'
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FLAG_DIR="${FLAG_DIR:-outputs/handoff}"
DONE_FLAG="${DONE_FLAG:-${FLAG_DIR}/gemma_lora_k3_eval_done}"
CONFIG="${CONFIG:-configs/grpo_gemma_k0_smoke.yaml}"
MODEL_LOCAL="${MODEL_LOCAL:-$HOME/Models/gemma-3-270m-it}"
MODEL_WORKER="${MODEL_WORKER:-$HOME/Models/gemma-3-270m-it}"
WORKER_HOST="${WORKER_HOST:-mini3}"
WORKER_USER="${WORKER_USER:-yuvrajsingh3}"
ADAPTER_REMOTE="${ADAPTER_REMOTE:-~/grpo_adapters/gemma-k0-smoke/grpo}"
TMUX_WORKER="${TMUX_WORKER:-grpo-worker-gemma-k0}"
TMUX_TRAIN="${TMUX_TRAIN:-grpo-gemma-k0-smoke}"
LOG="${LOG:-outputs/handoff/grpo_gemma_k0_smoke_queue.log}"
mkdir -p "$FLAG_DIR" outputs/grpo-gemma-k0-smoke

ts() { date '+%Y-%m-%d %H:%M:%S'; }

still_busy_mini1() {
  tmux has-session -t eval-gemma-lora-k3 2>/dev/null \
    || tmux has-session -t eval-gemma-lora-k3-k3 2>/dev/null \
    || tmux has-session -t wait-gemma-lora-k3 2>/dev/null \
    || pgrep -f 'gemma_lora_k3_chain.sh' >/dev/null 2>&1
}

echo "[$(ts)] queue GRPO Gemma k0 smoke — wait for ${DONE_FLAG} + idle mini1 eval" | tee -a "$LOG"

while true; do
  if [[ -f "$DONE_FLAG" ]] && ! still_busy_mini1; then
    echo "[$(ts)] mini1 LoRA-k3 eval finished — launching GRPO smoke" | tee -a "$LOG"
    break
  fi
  echo "[$(ts)] waiting… flag=$([[ -f $DONE_FLAG ]] && echo yes || echo no) busy=$(still_busy_mini1 && echo yes || echo no)" | tee -a "$LOG"
  sleep 60
done

# Seed a LoRA adapter locally so the worker can mount something valid at boot.
echo "[$(ts)] seeding initial LoRA adapter" | tee -a "$LOG"
uv run python - <<PY 2>&1 | tee -a "$LOG"
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

model_name = "${MODEL_LOCAL}"
out = Path("outputs/grpo-gemma-k0-smoke/adapter_latest")
out.mkdir(parents=True, exist_ok=True)
dtype = torch.bfloat16 if torch.backends.mps.is_available() else torch.float32
base = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype=dtype, trust_remote_code=True, device_map="cpu"
)
peft = get_peft_model(
    base,
    LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        task_type="CAUSAL_LM", bias="none",
    ),
)
peft.save_pretrained(out)
print("seeded", out)
PY

# Push adapter + ensure remote dir
echo "[$(ts)] rsync adapter → ${WORKER_USER}@${WORKER_HOST}:${ADAPTER_REMOTE}" | tee -a "$LOG"
ssh "${WORKER_USER}@${WORKER_HOST}" "mkdir -p ${ADAPTER_REMOTE}"
rsync -az --delete "outputs/grpo-gemma-k0-smoke/adapter_latest/" \
  "${WORKER_USER}@${WORKER_HOST}:${ADAPTER_REMOTE}/"

# Start vllm-metal worker on mini3
echo "[$(ts)] start worker tmux ${TMUX_WORKER} on ${WORKER_HOST}" | tee -a "$LOG"
ssh "${WORKER_USER}@${WORKER_HOST}" "bash -s" <<REMOTE | tee -a "$LOG"
set -euo pipefail
tmux kill-session -t '${TMUX_WORKER}' 2>/dev/null || true
mkdir -p ${ADAPTER_REMOTE}
source "\$HOME/.venv-vllm-metal/bin/activate"
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1
# Use local gemma path on mini3
MODEL='${MODEL_WORKER}'
if [[ ! -d "\$MODEL" ]]; then MODEL="\$HOME/Models/gemma-3-270m-it"; fi
tmux new-session -d -s '${TMUX_WORKER}' \
  "source \$HOME/.venv-vllm-metal/bin/activate; \
   export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1; \
   exec vllm serve \$MODEL --host 0.0.0.0 --port 8080 --dtype bfloat16 \
     --enable-lora --lora-modules grpo=${ADAPTER_REMOTE} --max-lora-rank 32 \
     --gpu-memory-utilization 0.9 2>&1 | tee \$HOME/grpo_adapters/gemma-k0-smoke/worker.log"
echo "worker session started"
REMOTE

# Wait for health over Thunderbolt
echo "[$(ts)] waiting for http://10.10.0.3:8080/health" | tee -a "$LOG"
for i in $(seq 1 120); do
  if curl -sf -m 2 http://10.10.0.3:8080/health >/dev/null 2>&1; then
    echo "[$(ts)] worker healthy after ${i}s" | tee -a "$LOG"
    break
  fi
  sleep 2
  if (( i == 120 )); then
    echo "[$(ts)] ERROR: worker never became healthy" | tee -a "$LOG"
    exit 1
  fi
done

# Train on mini1
echo "[$(ts)] starting GRPO smoke tmux ${TMUX_TRAIN}" | tee -a "$LOG"
tmux kill-session -t "$TMUX_TRAIN" 2>/dev/null || true
tmux new-session -d -s "$TMUX_TRAIN" \
  "cd '${ROOT}' && \
   export SKIP_LOGIN_CHECK=1 SKIP_TRACKIO_DASH=1 \
     PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 && \
   CONFIG='${CONFIG}' ./run.sh grpo --skip-passk 2>&1 | tee outputs/grpo-gemma-k0-smoke/train_console.log"

echo "[$(ts)] armed — attach: tmux attach -t ${TMUX_TRAIN}" | tee -a "$LOG"
date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/grpo_gemma_k0_smoke_started"
