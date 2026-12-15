#!/usr/bin/env bash
# Gemma-3-270m-it line (mini3): wait for baseline k∈{0,1,3,5} → Optuna k=0 → full-FT.
# Same shape as SmolLM2 k=0 (Optuna @512 subset → full data SFT → eval → Hub).
#   STAGE=all|optuna|sft|eval bash scripts/gemma_k0_chain.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAGE="${STAGE:-all}"
MODEL="${MODEL:-$HOME/models/gemma-3-270m-it}"
BASE_OUT="${BASE_OUT:-outputs/lm_eval/gemma-3-270m-it-reasoning-gsm8k-k0-1-3-5-3seeds}"
KS=(${BASE_KS:-0 1 3 5})
SEEDS=(${SEEDS:-7 42 1234})
# Gemma-3 on MPS: float16 → NaN logits / empty gens; force bf16 for evals.
DTYPE="${DTYPE:-bfloat16}"
MAX_LENGTH="${MAX_LENGTH:-512}"
FLAG_DIR="${FLAG_DIR:-outputs/handoff}"
SFT_BASE_YAML="${SFT_BASE_YAML:-${FLAG_DIR}/gemma_sft_base.yaml}"
SFT_TRAIN_YAML="${SFT_TRAIN_YAML:-${FLAG_DIR}/gemma_sft_k0_train.yaml}"
OPTUNA_OUT="${OPTUNA_OUT:-outputs/optuna/gemma-sft-gsm8k-lr-k0}"
SFT_OUT="${SFT_OUT:-outputs/sft-gemma-gsm8k-full-k0}"
EVAL_OUT="${EVAL_OUT:-outputs/lm_eval/mathy-gemma-sft-full-k0-gsm8k-k0-3seeds}"
HUB_MODEL="${HUB_MODEL:-YuvrajSingh9886/mathy-gemma-sft}"
TMUX_OPTUNA="${TMUX_OPTUNA:-gemma-optuna-k0}"
TMUX_SFT="${TMUX_SFT:-gemma-sft-full-k0}"
TMUX_EVAL="${TMUX_EVAL:-eval-gemma-sft-full-k0}"
TMUX_BASE="${TMUX_BASE:-gemma-base-k015}"

mkdir -p "$FLAG_DIR" "$SFT_OUT" "$EVAL_OUT" "$OPTUNA_OUT" outputs/optuna
ts(){ date '+%Y-%m-%dT%H:%M:%S%z'; }

write_base_yaml() {
  cat >"$SFT_BASE_YAML" <<YAML
# Gemma-3-270m-it SFT base (k=0 Optuna / full-FT). Local flat weights on mini3.
model_name: ${MODEL}
output_dir: ${SFT_OUT}
seed: 42
hub_model_id: ${HUB_MODEL}
after_sft: false
tracking:
  backend: trackio
  project: mathy-gemma-sft
  run_name: gemma-sft-full-gsm8k-k0
  space_id: YuvrajSingh9886/mathy-trackio
  also_wandb: false
wandb:
  project: mathy-gemma-sft
  entity: null
  run_name: gemma-sft-full-gsm8k-k0
  base_url: https://api.wandb.ai
data:
  dataset_name: openai/gsm8k
  subset: main
  train_split: train
  eval_split: test
  max_train_samples: null
  max_eval_samples: null
  num_fewshot: 0
  fewshot_seed: 7
train:
  learning_rate: 0.0001575
  optim: adamw_torch_fused
  per_device_train_batch_size: 1
  per_device_eval_batch_size: 1
  gradient_accumulation_steps: 2
  num_train_epochs: 4
  logging_steps: 10
  logging_first_step: true
  log_level: info
  eval_strategy: epoch
  save_strategy: epoch
  save_total_limit: 2
  load_best_model_at_end: true
  metric_for_best_model: eval_loss
  greater_is_better: false
  early_stopping_patience: 2
  early_stopping_threshold: 0.0
  max_length: ${MAX_LENGTH}
  packing: true
  assistant_only_loss: true
  gradient_checkpointing: true
  dataloader_pin_memory: false
  dataloader_num_workers: 0
  bf16: true
  fp16: false
  pad_to_multiple_of: 64
  include_num_input_tokens_seen: non_padding
lora:
  enabled: false
YAML
  echo "[$(ts)] wrote ${SFT_BASE_YAML}"
}

wait_baselines() {
  echo "[$(ts)] gemma_chain: waiting for baseline shards under ${BASE_OUT} …"
  while true; do
    local all=1
    for k in "${KS[@]}"; do
      for s in "${SEEDS[@]}"; do
        find "${BASE_OUT}/gsm8k-k${k}-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q . || all=0
      done
    done
    [[ "$all" -eq 1 ]] && break
    if ! tmux has-session -t "${TMUX_BASE}" 2>/dev/null; then
      local missing=0
      for k in "${KS[@]}"; do
        for s in "${SEEDS[@]}"; do
          find "${BASE_OUT}/gsm8k-k${k}-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q . || {
            echo "[$(ts)] baseline tmux dead; missing gsm8k-k${k}-s${s}" >&2
            missing=1
          }
        done
      done
      [[ "$missing" -eq 0 ]] && break
      exit 1
    fi
    sleep 180
  done
  uv run python scripts/lib/summarize_gsm8k_ksweep.py --root "${BASE_OUT}" --model "${MODEL}" || true
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/gemma_baseline_k015_done"
  echo "[$(ts)] baselines done"
}

run_optuna() {
  write_base_yaml
  if [[ -f "${OPTUNA_OUT}/best.json" ]]; then
    echo "[$(ts)] Optuna best.json present — skip sweep"
    return 0
  fi
  tmux kill-session -t "${TMUX_OPTUNA}" 2>/dev/null || true
  tmux new-session -d -s "${TMUX_OPTUNA}" bash -lc "
    export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
    cd '${ROOT}'
    export SKIP_LOGIN_CHECK=1 SKIP_TRACKIO_DASH=1
    export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
    echo \"[start] Gemma Optuna k=0 \$(date)\"
    CONFIG=configs/sft_optuna.yaml ./run.sh sweep \
      --base-config '${SFT_BASE_YAML}' \
      --num-fewshot 0 --fewshot-seed 7 --max-length ${MAX_LENGTH} --packing \
      --study-name gemma-sft-gsm8k-lr-k0 \
      --storage '${OPTUNA_OUT}.db' \
      --output-root '${OPTUNA_OUT}' \
      2>&1 | tee '${OPTUNA_OUT}-console.log'
    echo EXIT:\$?; echo DONE:\$(date)
  "
  echo "[$(ts)] launched tmux ${TMUX_OPTUNA}"
  while true; do
    [[ -f "${OPTUNA_OUT}/best.json" ]] && break
    if ! tmux has-session -t "${TMUX_OPTUNA}" 2>/dev/null; then
      [[ -f "${OPTUNA_OUT}/best.json" ]] && break
      echo "[$(ts)] ${TMUX_OPTUNA} dead without best.json — abort" >&2
      exit 1
    fi
    sleep 120
  done
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/gemma_k0_optuna_done"
  echo "[$(ts)] Optuna done → ${OPTUNA_OUT}/best.json"
}

build_train_yaml_from_best() {
  uv run python - <<PY
import json, yaml
from pathlib import Path
best = json.loads(Path("${OPTUNA_OUT}/best.json").read_text())
params = best.get("params") or best.get("optuna_best_params") or {}
lr = float(params.get("learning_rate") or best.get("learning_rate") or 1.575e-4)
base = yaml.safe_load(Path("${SFT_BASE_YAML}").read_text())
base["train"]["learning_rate"] = lr
base["train"]["max_length"] = int(${MAX_LENGTH})
base["output_dir"] = "${SFT_OUT}"
base["hub_model_id"] = "${HUB_MODEL}"
base["tracking"]["run_name"] = "gemma-sft-full-gsm8k-k0"
Path("${SFT_TRAIN_YAML}").write_text(yaml.safe_dump(base, sort_keys=False))
recipe = {
  "optuna_best": best,
  "learning_rate": lr,
  "max_length": int(${MAX_LENGTH}),
  "num_fewshot": 0,
  "train_config": "${SFT_TRAIN_YAML}",
  "model_name": "${MODEL}",
  "kind": "full",
}
Path("${FLAG_DIR}/gemma_k0_sft_recipe.json").write_text(json.dumps(recipe, indent=2))
print("lr", lr, "→", "${SFT_TRAIN_YAML}")
PY
}

run_sft() {
  build_train_yaml_from_best
  if [[ -f "${SFT_OUT}/final/config.json" || -f "${SFT_OUT}/final/adapter_config.json" ]]; then
    echo "[$(ts)] SFT final/ present — skip train"
  else
    tmux kill-session -t "${TMUX_SFT}" 2>/dev/null || true
    mkdir -p "${SFT_OUT}"
    tmux new-session -d -s "${TMUX_SFT}" bash -lc "
      export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
      cd '${ROOT}'
      export SKIP_LOGIN_CHECK=1 SKIP_TRACKIO_DASH=1
      export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
      echo \"[start] Gemma full-FT k=0 \$(date)\"
      CONFIG='${SFT_TRAIN_YAML}' ./run.sh sft 2>&1 | tee '${SFT_OUT}/train_console.log'
      echo EXIT:\$?; echo DONE:\$(date)
    "
    echo "[$(ts)] launched tmux ${TMUX_SFT}"
  fi
  while true; do
    [[ -f "${SFT_OUT}/final/config.json" || -f "${SFT_OUT}/final/adapter_config.json" ]] && break
    if ! tmux has-session -t "${TMUX_SFT}" 2>/dev/null; then
      [[ -f "${SFT_OUT}/final/config.json" || -f "${SFT_OUT}/final/adapter_config.json" ]] && break
      echo "[$(ts)] ${TMUX_SFT} dead without final/ — abort" >&2
      exit 1
    fi
    sleep 120
  done
  uv run python scripts/lib/ensure_best_final.py "${SFT_OUT}" || true
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/gemma_k0_sft_done"
  echo "[$(ts)] SFT done → ${SFT_OUT}/final"
}

run_eval() {
  FLAG_EVAL="${FLAG_DIR}/gemma_k0_eval_started"
  if [[ -f "${FLAG_EVAL}" ]]; then
    echo "[$(ts)] eval already flagged — skip launch"
  else
    tmux kill-session -t "${TMUX_EVAL}" 2>/dev/null || true
    tmux new-session -d -s "${TMUX_EVAL}" bash -lc "
      export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
      cd '${ROOT}'
      export SKIP_LOGIN_CHECK=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
      echo \"[start] Gemma full-FT k=0 lm_eval \$(date)\"
      MODEL='${SFT_OUT}/final' OUT_ROOT='${EVAL_OUT}' KS='0' SEEDS='7 42 1234' DTYPE='${DTYPE}' \
        ./scripts/eval_gsm8k_ksweep_seeds.sh
      echo EXIT:\$?; echo DONE:\$(date)
    "
    date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_EVAL}"
    echo "[$(ts)] launched tmux ${TMUX_EVAL}"
  fi
  while true; do
    local all=1
    for s in "${SEEDS[@]}"; do
      find "${EVAL_OUT}/gsm8k-k0-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q . || all=0
    done
    [[ "$all" -eq 1 ]] && break
    if ! tmux has-session -t "${TMUX_EVAL}" 2>/dev/null; then
      for s in "${SEEDS[@]}"; do
        find "${EVAL_OUT}/gsm8k-k0-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q . || {
          echo "[$(ts)] eval dead; missing seed $s" >&2; exit 1; }
      done
      break
    fi
    sleep 120
  done
  uv run python scripts/lib/summarize_gsm8k_ksweep.py --root "${EVAL_OUT}" --model "${SFT_OUT}/final" || true
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/gemma_k0_eval_done"
  echo "[$(ts)] post-SFT eval done"
  echo "[$(ts)] Hub upload: log in on mini3 (cd posttrain && uv run hf auth login), then KIND=full K=0 with Gemma paths / upload_arm."
}

case "$STAGE" in
  all)
    wait_baselines
    run_optuna
    run_sft
    run_eval
    ;;
  baseline|baselines) wait_baselines ;;
  optuna) run_optuna ;;
  sft) run_sft ;;
  eval) run_eval ;;
  *) echo "unknown STAGE=$STAGE (all|baseline|optuna|sft|eval)" >&2; exit 1 ;;
esac
echo "[$(ts)] gemma_k0_chain STAGE=${STAGE} complete"
