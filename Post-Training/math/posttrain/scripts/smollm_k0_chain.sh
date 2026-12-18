#!/usr/bin/env bash
# SmolLM2-360M-Instruct k=0: Optuna @512 packing → full-FT → eval (Gemma-chain shape).
# Fresh LR search by default (does not reuse older sft-full-k0/best.json).
#   STAGE=all|optuna|sft|eval bash scripts/smollm_k0_chain.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAGE="${STAGE:-all}"
MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
SEEDS=(${SEEDS:-7 42 1234})
DTYPE="${DTYPE:-float16}"
MAX_LENGTH="${MAX_LENGTH:-512}"
FLAG_DIR="${FLAG_DIR:-outputs/handoff}"
SFT_BASE_YAML="${SFT_BASE_YAML:-${FLAG_DIR}/smollm_sft_k0_base.yaml}"
SFT_TRAIN_YAML="${SFT_TRAIN_YAML:-${FLAG_DIR}/smollm_sft_k0_train.yaml}"
OPTUNA_OUT="${OPTUNA_OUT:-outputs/optuna/sft-full-k0-pack512}"
SFT_OUT="${SFT_OUT:-outputs/sft-gsm8k-full-k0}"
EVAL_OUT="${EVAL_OUT:-outputs/lm_eval/mathy-sft-full-k0-gsm8k-k0-3seeds}"
HUB_MODEL="${HUB_MODEL:-YuvrajSingh9886/mathy-sft}"
TMUX_OPTUNA="${TMUX_OPTUNA:-smollm-optuna-k0}"
TMUX_SFT="${TMUX_SFT:-smollm-sft-full-k0}"
TMUX_EVAL="${TMUX_EVAL:-eval-smollm-sft-full-k0}"
TMUX_WAIT="${TMUX_WAIT:-wait-smollm-k0}"
TRAIN_BS="${TRAIN_BS:-2}"

mkdir -p "$FLAG_DIR" "$SFT_OUT" "$EVAL_OUT" "$OPTUNA_OUT" outputs/optuna
ts(){ date '+%Y-%m-%dT%H:%M:%S%z'; }

write_base_yaml() {
  cat >"$SFT_BASE_YAML" <<YAML
# SmolLM2 k=0 SFT base — same length caps as Gemma k=0 (max_length=512, packing).
model_name: ${MODEL}
output_dir: ${SFT_OUT}
seed: 42
hub_model_id: ${HUB_MODEL}
after_sft: false
tracking:
  backend: trackio
  project: mathy-sft
  run_name: smollm-sft-full-gsm8k-k0
  space_id: YuvrajSingh9886/mathy-trackio
  also_wandb: false
wandb:
  project: mathy-sft
  entity: null
  run_name: smollm-sft-full-gsm8k-k0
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
  per_device_train_batch_size: ${TRAIN_BS}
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

run_optuna() {
  write_base_yaml
  if [[ -f "${OPTUNA_OUT}/best.json" ]]; then
    echo "[$(ts)] Optuna best.json present — skip sweep (${OPTUNA_OUT}/best.json)"
    return 0
  fi
  if tmux has-session -t "${TMUX_OPTUNA}" 2>/dev/null; then
    echo "[$(ts)] ${TMUX_OPTUNA} already running — wait for best.json"
  else
  mkdir -p "${OPTUNA_OUT}"
  tmux new-session -d -s "${TMUX_OPTUNA}" bash -lc "
    export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
    cd '${ROOT}'
    export SKIP_LOGIN_CHECK=1 SKIP_TRACKIO_DASH=1
    export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
    echo \"[start] SmolLM2 Optuna k=0 max${MAX_LENGTH} packing bs${TRAIN_BS} \$(date)\"
    CONFIG=configs/sft_optuna.yaml ./run.sh sweep \
      --base-config '${SFT_BASE_YAML}' \
      --num-fewshot 0 --fewshot-seed 7 --max-length ${MAX_LENGTH} --packing \
      --study-name sft-gsm8k-lr-k0-pack512 \
      --storage '${OPTUNA_OUT}.db' \
      --output-root '${OPTUNA_OUT}' \
      2>&1 | tee '${OPTUNA_OUT}-console.log'
    echo EXIT:\$?; echo DONE:\$(date)
  "
  echo "[$(ts)] launched tmux ${TMUX_OPTUNA}"
  fi
  while true; do
    [[ -f "${OPTUNA_OUT}/best.json" ]] && break
    if ! tmux has-session -t "${TMUX_OPTUNA}" 2>/dev/null; then
      [[ -f "${OPTUNA_OUT}/best.json" ]] && break
      echo "[$(ts)] ${TMUX_OPTUNA} dead without best.json — abort" >&2
      exit 1
    fi
    sleep 120
  done
  cp "${OPTUNA_OUT}/best.json" "${FLAG_DIR}/smollm_k0_optuna_best.json"
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/smollm_k0_optuna_done"
  echo "[$(ts)] Optuna done → ${OPTUNA_OUT}/best.json"
  uv run python scripts/sync_worklog.py optuna \
    --best "${OPTUNA_OUT}/best.json" --max-length "${MAX_LENGTH}" --eval-k 0 \
    || echo "[$(ts)] WARN: WORKLOG optuna sync failed" >&2
}

build_train_yaml_from_best() {
  uv run python - <<PY
import json, yaml
from pathlib import Path
best = json.loads(Path("${OPTUNA_OUT}/best.json").read_text())
params = best.get("best_params") or best.get("params") or best.get("optuna_best_params") or {}
lr = float(
    params.get("learning_rate")
    or best.get("best_learning_rate")
    or best.get("learning_rate")
    or 1.575e-4
)
base = yaml.safe_load(Path("${SFT_BASE_YAML}").read_text())
base["train"]["learning_rate"] = lr
base["train"]["max_length"] = int(${MAX_LENGTH})
base["train"]["packing"] = True
base["train"]["per_device_train_batch_size"] = int(${TRAIN_BS})
base["output_dir"] = "${SFT_OUT}"
base["hub_model_id"] = "${HUB_MODEL}"
base["tracking"]["run_name"] = "smollm-sft-full-gsm8k-k0"
Path("${SFT_TRAIN_YAML}").write_text(yaml.safe_dump(base, sort_keys=False))
recipe = {
  "optuna_best": best,
  "learning_rate": lr,
  "max_length": int(${MAX_LENGTH}),
  "packing": True,
  "num_fewshot": 0,
  "train_bs": int(${TRAIN_BS}),
  "train_config": "${SFT_TRAIN_YAML}",
  "model_name": "${MODEL}",
  "kind": "full",
  "optuna_out": "${OPTUNA_OUT}",
}
Path("${FLAG_DIR}/smollm_k0_sft_recipe.json").write_text(json.dumps(recipe, indent=2))
print("lr", lr, "max_length", ${MAX_LENGTH}, "bs", ${TRAIN_BS}, "→", "${SFT_TRAIN_YAML}")
PY
}

run_sft() {
  write_base_yaml
  build_train_yaml_from_best
  if [[ -f "${SFT_OUT}/final/config.json" || -f "${SFT_OUT}/final/adapter_config.json" ]]; then
    echo "[$(ts)] SFT final/ present — skip train"
  else
    tmux kill-session -t "${TMUX_SFT}" 2>/dev/null || true
    mkdir -p "${SFT_OUT}"
    RESUME_FLAG=""
    if compgen -G "${SFT_OUT}/checkpoint-*" > /dev/null; then
      RESUME_FLAG="--resume"
      echo "[$(ts)] checkpoints under ${SFT_OUT} — launching with --resume"
    fi
    tmux new-session -d -s "${TMUX_SFT}" bash -lc "
      export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
      cd '${ROOT}'
      export SKIP_LOGIN_CHECK=1 SKIP_TRACKIO_DASH=1
      export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
      echo \"[start] SmolLM2 full-FT k=0 max${MAX_LENGTH} packing bs${TRAIN_BS} ${RESUME_FLAG} \$(date)\"
      CONFIG='${SFT_TRAIN_YAML}' ./run.sh sft ${RESUME_FLAG} 2>&1 | tee '${SFT_OUT}/train_console.log'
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
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/smollm_k0_sft_done"
  echo "[$(ts)] SFT done → ${SFT_OUT}/final"
}

run_eval() {
  FLAG_EVAL="${FLAG_DIR}/smollm_k0_eval_started"
  if [[ -f "${FLAG_EVAL}" ]] && find "${EVAL_OUT}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q .; then
    echo "[$(ts)] eval already present — skip launch"
  else
    tmux kill-session -t "${TMUX_EVAL}" 2>/dev/null || true
    rm -f "${FLAG_EVAL}"
    tmux new-session -d -s "${TMUX_EVAL}" bash -lc "
      export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
      cd '${ROOT}'
      export SKIP_LOGIN_CHECK=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
      echo \"[start] SmolLM2 full-FT k=0 lm_eval \$(date)\"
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

  SUMMARY_JSON="${FLAG_DIR}/smollm_k0_eval_k0_summary.json"
  export EVAL_OUT SFT_OUT MAX_LENGTH SUMMARY_JSON
  uv run python - <<'PY'
import json, statistics, os
from pathlib import Path
root = Path(os.environ["EVAL_OUT"])
seeds = [7, 42, 1234]
strict, flex = [], []
for seed in seeds:
    shard = root / f"gsm8k-k0-s{seed}"
    hits = list(shard.rglob("results_*.json"))
    if not hits:
        raise SystemExit(f"missing results for {shard}")
    metrics = (json.loads(hits[0].read_text()).get("results") or {}).get("gsm8k") or {}
    strict.append(float(metrics["exact_match,strict-match"]))
    flex.append(float(metrics["exact_match,flexible-extract"]))
out = {
    "model": f"{os.environ['SFT_OUT']}/final",
    "train_num_fewshot": 0,
    "fewshot_seed": 7,
    "max_length": int(os.environ["MAX_LENGTH"]),
    "eval_k": 0,
    "seeds": seeds,
    "n_test": 1319,
    "strict_mean": statistics.mean(strict),
    "strict_std": statistics.stdev(strict) if len(strict) > 1 else 0.0,
    "flex_mean": statistics.mean(flex),
    "flex_std": statistics.stdev(flex) if len(flex) > 1 else 0.0,
    "strict_per_seed": dict(zip(seeds, strict)),
    "flex_per_seed": dict(zip(seeds, flex)),
    "eval_root": str(root),
    "kind": "full",
}
Path(os.environ["SUMMARY_JSON"]).write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
PY

  echo "[$(ts)] syncing WORKLOG GSM8K scores (k=0) + format rates …"
  uv run python scripts/sync_worklog.py final-eval --summary "${SUMMARY_JSON}" || true
  uv run python scripts/sync_worklog.py scores --skip-compare || true

  echo "[$(ts)] Hub upload full-FT k=0 (final/ only — no trial checkpoints) …"
  KIND=full K=0 EVAL_K=0 FEWSHOT_SEED=7 \
  SFT_OUT="${SFT_OUT}" EVAL_OUT="${EVAL_OUT}" FLAG_DIR="${FLAG_DIR}" \
  SUMMARY_JSON="${SUMMARY_JSON}" OPTUNA_DIR="${OPTUNA_OUT}" \
  HUB_OPTUNA_PREFIX="optuna/sft-full-k0-pack512" \
  DONE_FLAG="${FLAG_DIR}/smollm_k0_hub_upload_done" \
    bash scripts/lib/hub/upload_arm.sh \
    || echo "[$(ts)] WARN: Hub upload failed — re-run upload_arm.sh" >&2

  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/smollm_k0_eval_done"
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/smollm_k0_worklog_synced"
  echo "[$(ts)] post-SFT eval done — WORKLOG + Hub updated"
}

case "$STAGE" in
  all)
    run_optuna
    run_sft
    run_eval
    ;;
  optuna) run_optuna ;;
  sft) run_sft ;;
  eval) run_eval ;;
  *) echo "unknown STAGE=$STAGE (all|optuna|sft|eval)" >&2; exit 1 ;;
esac
echo "[$(ts)] smollm_k0_chain STAGE=${STAGE} complete"
