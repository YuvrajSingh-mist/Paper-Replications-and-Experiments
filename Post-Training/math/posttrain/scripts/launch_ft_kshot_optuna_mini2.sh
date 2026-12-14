#!/usr/bin/env bash
# Sync → launch full-FT LR Optuna with k demos in train prompts on mini2.
#   K=3 FEWSHOT_SEED=7 MAX_LENGTH=2048 bash scripts/launch_ft_kshot_optuna_mini2.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

K="${K:-3}"
FEWSHOT_SEED="${FEWSHOT_SEED:-7}"
MAX_LENGTH="${MAX_LENGTH:-2048}"
STUDY_NAME="${STUDY_NAME:-sft-gsm8k-lr-bs1-bf16-sub2k-k${K}-seed${FEWSHOT_SEED}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/optuna/sft-gsm8k-lr-k${K}}"
TMUX_NAME="${TMUX_NAME:-sft-optuna-k${K}}"
FLAG_DIR="${FLAG_DIR:-outputs/handoff}"
REMOTE_ROOT='Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain'
mkdir -p "$FLAG_DIR" outputs/optuna

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

# packing@2048 OOMs MPS
PACKING=false
if [[ "$MAX_LENGTH" -lt 2048 ]]; then
  PACKING=true
fi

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
cfg["trial"]["train_overrides"] = {
    "max_length": int("${MAX_LENGTH}"),
    "packing": ("${PACKING}" == "true"),
    "per_device_train_batch_size": 1,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 2,
}
p.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"wrote {p} k=${K} seed=${FEWSHOT_SEED} max=${MAX_LENGTH} packing={cfg['trial']['train_overrides']['packing']}")
PY

echo "[$(ts)] sync → mini2"
bash scripts/sync_minis.sh

echo "[$(ts)] launch ${TMUX_NAME} on mini2"
ssh -o BatchMode=yes mini2 "export PATH=\$HOME/.local/bin:/opt/homebrew/bin:\$PATH
  cd \$HOME/${REMOTE_ROOT}
  mkdir -p outputs/optuna outputs/handoff
  tmux kill-session -t ${TMUX_NAME} 2>/dev/null || true
  tmux new-session -d -s ${TMUX_NAME} \"bash -lc '
    cd \$HOME/${REMOTE_ROOT}
    export PATH=\\\$HOME/.local/bin:/opt/homebrew/bin:\\\$PATH
    export SKIP_LOGIN_CHECK=1
    export PYTORCH_ENABLE_MPS_FALLBACK=1
    export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
    echo \\\"[start] full-FT Optuna k=${K} seed=${FEWSHOT_SEED} max_length=${MAX_LENGTH} \\\$(date)\\\"
    CONFIG=configs/sft_optuna.yaml ./run.sh sweep 2>&1 | tee -a ${OUTPUT_ROOT}-console.log
    echo OPTUNA_EXIT:\\\$?
    if [[ -f ${OUTPUT_ROOT}/best.json ]]; then
      cp ${OUTPUT_ROOT}/best.json outputs/handoff/ft_k${K}_optuna_best.json
    fi
  '\"
  tmux ls
"

date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/ft_k${K}_optuna_started_mini2"
echo "[$(ts)] started → ${FLAG_DIR}/ft_k${K}_optuna_started_mini2"

# brief health check
sleep 4
ssh -o BatchMode=yes mini2 "export PATH=\$HOME/.local/bin:/opt/homebrew/bin:\$PATH
  tmux has-session -t ${TMUX_NAME}
  tmux capture-pane -t ${TMUX_NAME} -p -S -40 | tail -30
"
