#!/usr/bin/env bash
# After LoRA k=0 eval finishes, launch full-FT LR Optuna with k demos in train prompts
# on the first free Mac Mini (prefer mini2).
#
# Gates:
#   1) outputs/handoff/ft_k${K}_max_length (or MAX_LENGTH=…)
#   2) Prefer free mini2 immediately (LoRA on mini1 does NOT block mini2).
#      WAIT_LORA=1 to also wait for LoRA k=0 on mini1 before launching locally.
#
# Prefer: bash scripts/launch_ft_kshot_optuna_mini2.sh when mini2 is free.
#
# Env:
#   K=3 (default)  FEWSHOT_SEED=7  MAX_LENGTH=… (or handoff file)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

K="${K:-3}"
FEWSHOT_SEED="${FEWSHOT_SEED:-7}"
LORA_OUT="${LORA_OUT:-outputs/lm_eval/mathy-sft-lora-gsm8k-k0-5-3seeds}"
SEEDS="${SEEDS:-7 42 1234}"
WAIT_LORA="${WAIT_LORA:-0}"
FLAG_DIR="${FLAG_DIR:-outputs/handoff}"
MAX_LENGTH_FILE="${MAX_LENGTH_FILE:-${FLAG_DIR}/ft_k${K}_max_length}"
STUDY_NAME="${STUDY_NAME:-sft-gsm8k-lr-bs1-bf16-sub2k-k${K}-seed${FEWSHOT_SEED}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/optuna/sft-gsm8k-lr-k${K}}"
TMUX_NAME="${TMUX_NAME:-sft-optuna-k${K}}"
mkdir -p "$FLAG_DIR" outputs/optuna

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

lora_done() {
  for s in ${SEEDS}; do
    if ! find "${LORA_OUT}/gsm8k-k0-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q .; then
      return 1
    fi
  done
  return 0
}

resolve_max_length() {
  if [[ -n "${MAX_LENGTH:-}" ]]; then
    echo "${MAX_LENGTH}"
    return
  fi
  if [[ -f "${MAX_LENGTH_FILE}" ]]; then
    tr -d '[:space:]' <"${MAX_LENGTH_FILE}"
    return
  fi
  return 1
}

write_optuna_overrides() {
  local ml="$1"
  # Patch active sft_optuna.yaml study paths + k-shot data (single file, no forks).
  uv run python - <<PY
from pathlib import Path
import yaml
p = Path("configs/sft_optuna.yaml")
cfg = yaml.safe_load(p.read_text())
cfg.setdefault("study", {})
cfg["study"]["name"] = "${STUDY_NAME}"
cfg["study"]["storage"] = "outputs/optuna/sft-gsm8k-lr-k${K}.db"
cfg.setdefault("trial", {})
cfg["trial"]["output_root"] = "${OUTPUT_ROOT}"
cfg["trial"]["data_overrides"] = {
    "num_fewshot": int("${K}"),
    "fewshot_seed": int("${FEWSHOT_SEED}"),
}
# packing@2048 OOMs MPS (fills every step); keep false for long windows
_packing = False if int("${ml}") >= 2048 else True
cfg["trial"]["train_overrides"] = {
    "max_length": int("${ml}"),
    "packing": _packing,
    "per_device_train_batch_size": 1,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 2,
}
p.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"wrote {p} max_length=${ml} k=${K} seed=${FEWSHOT_SEED} packing={_packing}")
PY
}

sync_project() {
  echo "[$(ts)] syncing project → mini2 before launch"
  bash "${ROOT}/scripts/sync_minis.sh"
}

launch_local() {
  local ml="$1"
  write_optuna_overrides "$ml"
  sync_project
  tmux kill-session -t "${TMUX_NAME}" 2>/dev/null || true
  tmux new-session -d -s "${TMUX_NAME}" bash -lc "
    cd '${ROOT}'
    export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
    export SKIP_LOGIN_CHECK=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
    echo \"[start] full-FT Optuna k=${K} seed=${FEWSHOT_SEED} max_length=${ml} \$(date)\"
    CONFIG=configs/sft_optuna.yaml ./run.sh sweep 2>&1 | tee '${OUTPUT_ROOT}-console.log'
    echo OPTUNA_EXIT:\$?
    [[ -f '${OUTPUT_ROOT}/best.json' ]] && cp '${OUTPUT_ROOT}/best.json' '${FLAG_DIR}/ft_k${K}_optuna_best.json'
  "
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/ft_k${K}_optuna_started_mini1"
  echo "[$(ts)] launched ${TMUX_NAME} on mini1 (max_length=${ml})"
}

launch_mini2() {
  local ml="$1"
  write_optuna_overrides "$ml"
  sync_project
  ssh -o BatchMode=yes mini2 "export PATH=\$HOME/.local/bin:/opt/homebrew/bin:\$PATH
    cd \$HOME/Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain
    tmux kill-session -t ${TMUX_NAME} 2>/dev/null || true
    tmux new-session -d -s ${TMUX_NAME} bash -lc '
      cd \$HOME/Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain
      export PATH=\$HOME/.local/bin:/opt/homebrew/bin:\$PATH
      export SKIP_LOGIN_CHECK=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
      echo \"[start] full-FT Optuna k=${K} seed=${FEWSHOT_SEED} max_length=${ml} \$(date)\"
      CONFIG=configs/sft_optuna.yaml ./run.sh sweep 2>&1 | tee ${OUTPUT_ROOT}-console.log
      echo OPTUNA_EXIT:\$?
      [[ -f ${OUTPUT_ROOT}/best.json ]] && cp ${OUTPUT_ROOT}/best.json outputs/handoff/ft_k${K}_optuna_best.json
    '
  "
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/ft_k${K}_optuna_started_mini2"
  echo "[$(ts)] launched ${TMUX_NAME} on mini2 (max_length=${ml})"
}

mini2_busy() {
  ssh -o BatchMode=yes -o ConnectTimeout=8 mini2 \
    'export PATH=$HOME/.local/bin:/opt/homebrew/bin:$PATH
     tmux ls 2>/dev/null | grep -E "sft-optuna|sft-full|eval-sft" || true
     pgrep -f "run.sh sweep|sft.train|optuna" 2>/dev/null || true' | grep -q .
}

echo "[$(ts)] queue: full-FT Optuna k=${K} seed=${FEWSHOT_SEED} (mini2 preferred; WAIT_LORA=${WAIT_LORA})"
while true; do
  if [[ -f "${FLAG_DIR}/ft_k${K}_optuna_started_mini1" ]] || [[ -f "${FLAG_DIR}/ft_k${K}_optuna_started_mini2" ]]; then
    echo "[$(ts)] already started — exit"
    exit 0
  fi
  if ! ml="$(resolve_max_length)"; then
    echo "[$(ts)] waiting for max_length in ${MAX_LENGTH_FILE} (or MAX_LENGTH=…)"
    sleep 60
    continue
  fi
  # Prefer free mini2 immediately — don't block on mini1 LoRA.
  if ! mini2_busy; then
    echo "[$(ts)] mini2 free — launching max_length=${ml}"
    launch_mini2 "$ml" || launch_local "$ml"
    exit 0
  fi
  if [[ "${WAIT_LORA}" == "1" ]] && ! lora_done; then
    echo "[$(ts)] mini2 busy; WAIT_LORA=1 — waiting LoRA k=0…"
    sleep 120
    continue
  fi
  if tmux has-session -t eval-sft-lora 2>/dev/null || tmux has-session -t sft-lora-full 2>/dev/null; then
    echo "[$(ts)] mini2 busy + mini1 training/eval up — wait"
    sleep 120
    continue
  fi
  echo "[$(ts)] launching on mini1 max_length=${ml}"
  launch_local "$ml"
  exit 0
done
