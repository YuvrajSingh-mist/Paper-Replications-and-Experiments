#!/usr/bin/env bash
# Gemma-3-270m-it LoRA k=3 (mini1): fresh Optuna (lr+r+α) → full-data LoRA → eval → WORKLOG + Hub.
# Same pipeline shape as gemma_k0_chain. Does NOT reuse any k=0/k=1/SmolLM best.json.
#
#   STAGE=all|optuna|sft|eval bash scripts/gemma_lora_k3_chain.sh
#   FORCE_FRESH_OPTUNA=1 STAGE=optuna bash scripts/gemma_lora_k3_chain.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAGE="${STAGE:-all}"
MODEL="${MODEL:-$HOME/models/gemma-3-270m-it}"
K="${K:-3}"
EVAL_K="${EVAL_K:-$K}"
FEWSHOT_SEED="${FEWSHOT_SEED:-7}"
SEEDS=(${SEEDS:-7 42 1234})
# Gemma-3 on MPS: float16 → NaN; bf16 for train+eval.
DTYPE="${DTYPE:-bfloat16}"
# k=3 demos need long window; packing off (same as SmolLM LoRA k=3).
MAX_LENGTH="${MAX_LENGTH:-2048}"
FLAG_DIR="${FLAG_DIR:-outputs/handoff}"
SFT_BASE_YAML="${SFT_BASE_YAML:-${FLAG_DIR}/gemma_lora_k${K}_base.yaml}"
SFT_TRAIN_YAML="${SFT_TRAIN_YAML:-${FLAG_DIR}/gemma_lora_k${K}_train.yaml}"
# Dedicated Gemma LoRA k=3 study — never SmolLM / Gemma full-FT paths.
OPTUNA_OUT="${OPTUNA_OUT:-outputs/optuna/gemma-sft-lora-k${K}}"
SFT_OUT="${SFT_OUT:-outputs/sft-gemma-lora-gsm8k-full-k${K}}"
EVAL_OUT="${EVAL_OUT:-outputs/lm_eval/mathy-gemma-sft-lora-k${K}-gsm8k-k${EVAL_K}-3seeds}"
HUB_MODEL="${HUB_MODEL:-YuvrajSingh9886/mathy-gemma-sft-lora-k${K}}"
HUB_DATA="${HUB_DATA:-YuvrajSingh9886/Mathy}"
TMUX_OPTUNA="${TMUX_OPTUNA:-gemma-optuna-lora-k${K}}"
TMUX_SFT="${TMUX_SFT:-gemma-lora-full-k${K}}"
TMUX_EVAL="${TMUX_EVAL:-eval-gemma-lora-k${K}-k${EVAL_K}}"

mkdir -p "$FLAG_DIR" "$SFT_OUT" "$EVAL_OUT" "$OPTUNA_OUT" outputs/optuna
ts(){ date '+%Y-%m-%dT%H:%M:%S%z'; }

case "${OPTUNA_OUT}" in
  *sft-gsm8k-lora-k*|*sft-lora-k*|*gemma-sft-gsm8k-lr-k0*|*gemma-sft-gsm8k-lr-k1*|*pack512*)
    # Allow only gemma-sft-lora-k{N}
    if [[ "${OPTUNA_OUT}" != *gemma-sft-lora-k* ]]; then
      echo "[$(ts)] REFUSE: OPTUNA_OUT=${OPTUNA_OUT} is not a gemma-sft-lora study" >&2
      exit 2
    fi
    ;;
esac

if [[ ! -f "${MODEL}/config.json" && ! -f "${MODEL}/model.safetensors" ]]; then
  echo "[$(ts)] missing Gemma weights at MODEL=${MODEL}" >&2
  exit 2
fi

write_base_yaml() {
  cat >"$SFT_BASE_YAML" <<YAML
# Gemma-3-270m-it LoRA SFT base (k=${K} Optuna / full-data). Fresh LR+r+α — not reused from other arms.
model_name: ${MODEL}
output_dir: ${SFT_OUT}
seed: 42
hub_model_id: ${HUB_MODEL}
after_sft: false
tracking:
  backend: trackio
  project: mathy-gemma-sft-lora
  run_name: gemma-sft-lora-gsm8k-k${K}
  space_id: YuvrajSingh9886/mathy-trackio
  also_wandb: false
wandb:
  project: mathy-gemma-sft-lora
  entity: null
  run_name: gemma-sft-lora-gsm8k-k${K}
  base_url: https://api.wandb.ai
data:
  dataset_name: openai/gsm8k
  subset: main
  train_split: train
  eval_split: test
  max_train_samples: null
  max_eval_samples: null
  num_fewshot: ${K}
  fewshot_seed: ${FEWSHOT_SEED}
train:
  learning_rate: 0.0002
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
  packing: false
  assistant_only_loss: true
  gradient_checkpointing: true
  dataloader_pin_memory: false
  dataloader_num_workers: 0
  bf16: true
  fp16: false
  pad_to_multiple_of: 64
  include_num_input_tokens_seen: non_padding
lora:
  enabled: true
  r: 16
  alpha: 128
  dropout: 0.05
  bias: none
  target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj
  hub_model_id: ${HUB_MODEL}
  tracking_project: mathy-gemma-sft-lora
YAML
  echo "[$(ts)] wrote ${SFT_BASE_YAML} (Gemma LoRA k=${K} max_length=${MAX_LENGTH} packing=false)"
}

run_optuna() {
  write_base_yaml
  if [[ -f "${OPTUNA_OUT}/best.json" && "${FORCE_FRESH_OPTUNA:-0}" != "1" ]]; then
    echo "[$(ts)] Optuna Gemma-LoRA k=${K} best.json present — skip (FORCE_FRESH_OPTUNA=1 to redo)"
    return 0
  fi
  if [[ "${FORCE_FRESH_OPTUNA:-0}" == "1" ]]; then
    echo "[$(ts)] FORCE_FRESH_OPTUNA=1 — wiping ${OPTUNA_OUT} (+ db/console)"
    rm -rf "${OPTUNA_OUT}"
    rm -f "${OPTUNA_OUT}.db" "${OPTUNA_OUT}-console.log"
    mkdir -p "${OPTUNA_OUT}"
  fi

  tmux kill-session -t "${TMUX_OPTUNA}" 2>/dev/null || true
  tmux new-session -d -s "${TMUX_OPTUNA}" bash -lc "
    export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
    cd '${ROOT}'
    export SKIP_LOGIN_CHECK=1 SKIP_TRACKIO_DASH=1
    export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
    if [[ -f \"\$HOME/.cache/huggingface/token\" ]]; then
      export HF_TOKEN=\"\$(cat \"\$HOME/.cache/huggingface/token\")\"
      export HUGGING_FACE_HUB_TOKEN=\"\$HF_TOKEN\"
    fi
    echo \"[start] Gemma LoRA Optuna k=${K} max${MAX_LENGTH} FRESH (lr+r+α) \$(date)\"
    CONFIG=configs/sft_optuna.yaml ./run.sh sweep \\
      --lora --study-tag gemma-lora \\
      --base-config '${SFT_BASE_YAML}' \\
      --num-fewshot ${K} --fewshot-seed ${FEWSHOT_SEED} --max-length ${MAX_LENGTH} --no-packing \\
      --study-name gemma-sft-lora-k${K} \\
      --storage '${OPTUNA_OUT}.db' \\
      --output-root '${OPTUNA_OUT}' \\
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
  if grep -qE 'sft-gsm8k-lora-k|gemma-sft-gsm8k-lr-k0|sft-full-k0-pack512' "${OPTUNA_OUT}/best.json" 2>/dev/null; then
    echo "[$(ts)] REFUSE: best.json looks copied from another arm" >&2
    exit 2
  fi
  cp "${OPTUNA_OUT}/best.json" "${FLAG_DIR}/gemma_lora_k${K}_optuna_best.json"
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/gemma_lora_k${K}_optuna_done"
  echo "[$(ts)] Optuna Gemma-LoRA k=${K} done → ${OPTUNA_OUT}/best.json"
  uv run python scripts/sync_worklog.py optuna \
    --best "${OPTUNA_OUT}/best.json" --max-length "${MAX_LENGTH}" --eval-k "${EVAL_K}" \
    || true
}

build_train_yaml_from_best() {
  BEST_JSON_PATH="${OPTUNA_OUT}/best.json" SFT_CONFIG_PATH="${SFT_TRAIN_YAML}" \
  MAX_LENGTH="$MAX_LENGTH" K="$K" FEWSHOT_SEED="$FEWSHOT_SEED" \
  SFT_OUT_DIR="$SFT_OUT" HUB_MODEL="$HUB_MODEL" MODEL_NAME="$MODEL" \
  FLAG_DIR="$FLAG_DIR" SFT_BASE="${SFT_BASE_YAML}" \
  uv run python - <<'PY'
import json, os
from pathlib import Path
import yaml

best_path = Path(os.environ["BEST_JSON_PATH"])
# Hard refuse known foreign best.json locations if somehow pointed here.
forbidden = [
    Path("outputs/optuna/gemma-sft-gsm8k-lr-k0/best.json"),
    Path("outputs/optuna/gemma-sft-gsm8k-lr-k1/best.json"),
    Path("outputs/optuna/sft-full-k0-pack512/best.json"),
    Path("outputs/optuna/sft-gsm8k-lora-k3/best.json"),
]
for f in forbidden:
    if best_path.resolve() == f.resolve():
        raise SystemExit(f"REFUSE: refusing foreign best.json {f}")

best = json.loads(best_path.read_text())
params = best.get("best_params") or best.get("params") or best.get("optuna_best_params") or {}
if "learning_rate" not in params and "learning_rate" in best:
    params = {**params, "learning_rate": best["learning_rate"]}
lr = float(params["learning_rate"])
r = int(params.get("lora_r", 16))
alpha = int(params.get("lora_alpha", 128))
ml = int(os.environ["MAX_LENGTH"])
k = int(os.environ["K"])
fs = int(os.environ["FEWSHOT_SEED"])

base = Path(os.environ.get("SFT_BASE") or f"outputs/handoff/gemma_lora_k{k}_base.yaml")
if base.is_file():
    cfg = yaml.safe_load(base.read_text())
else:
    cfg = yaml.safe_load(Path("configs/sft.yaml").read_text())

cfg["model_name"] = os.environ["MODEL_NAME"]
cfg["output_dir"] = os.environ["SFT_OUT_DIR"]
cfg["after_sft"] = False
cfg["hub_model_id"] = os.environ["HUB_MODEL"]
cfg.setdefault("data", {})
cfg["data"]["num_fewshot"] = k
cfg["data"]["fewshot_seed"] = fs
cfg.setdefault("train", {})
cfg["train"]["learning_rate"] = lr
cfg["train"]["max_length"] = ml
cfg["train"]["packing"] = False
cfg["train"]["bf16"] = True
cfg["train"]["fp16"] = False
cfg["train"]["per_device_train_batch_size"] = 1
cfg["train"]["per_device_eval_batch_size"] = 1
cfg["train"]["gradient_accumulation_steps"] = 2
lora = cfg.setdefault("lora", {})
lora["enabled"] = True
lora["r"] = r
lora["alpha"] = alpha
lora["hub_model_id"] = os.environ["HUB_MODEL"]
run = f"gemma-sft-lora-gsm8k-k{k}-seed{fs}-lr{lr:.2e}-r{r}-a{alpha}"
if cfg.get("tracking"):
    cfg["tracking"]["run_name"] = run
    cfg["tracking"]["project"] = "mathy-gemma-sft-lora"
if cfg.get("wandb"):
    cfg["wandb"]["run_name"] = run
note = {
    "optuna_best": best,
    "optuna_path": str(best_path),
    "learning_rate": lr,
    "lora_r": r,
    "lora_alpha": alpha,
    "num_fewshot": k,
    "fewshot_seed": fs,
    "max_length": ml,
    "packing": False,
    "train_config": os.environ["SFT_CONFIG_PATH"],
    "model_name": os.environ["MODEL_NAME"],
    "kind": "lora",
    "reused_foreign_best": False,
}
recipe = Path(os.environ["FLAG_DIR"]) / f"gemma_lora_k{k}_sft_recipe.json"
recipe.write_text(json.dumps(note, indent=2) + "\n")
Path(os.environ["SFT_CONFIG_PATH"]).write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"wrote LoRA train cfg lr={lr} r={r} alpha={alpha} k={k} max={ml}")
PY
}

run_sft() {
  build_train_yaml_from_best
  if [[ -f "${SFT_OUT}/final/adapter_config.json" || -f "${SFT_OUT}/final/config.json" ]]; then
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
      if [[ -f \"\$HOME/.cache/huggingface/token\" ]]; then
        export HF_TOKEN=\"\$(cat \"\$HOME/.cache/huggingface/token\")\"
        export HUGGING_FACE_HUB_TOKEN=\"\$HF_TOKEN\"
      fi
      echo \"[start] Gemma LoRA full-data k=${K} (LR/r/α from Gemma-LoRA k=${K} Optuna only) ${RESUME_FLAG} \$(date)\"
      CONFIG='${SFT_TRAIN_YAML}' ./run.sh sft ${RESUME_FLAG} 2>&1 | tee '${SFT_OUT}/train_console.log'
      echo EXIT:\$?; echo DONE:\$(date)
    "
    echo "[$(ts)] launched tmux ${TMUX_SFT}"
  fi
  while true; do
    [[ -f "${SFT_OUT}/final/adapter_config.json" || -f "${SFT_OUT}/final/config.json" ]] && break
    if ! tmux has-session -t "${TMUX_SFT}" 2>/dev/null; then
      [[ -f "${SFT_OUT}/final/adapter_config.json" || -f "${SFT_OUT}/final/config.json" ]] && break
      echo "[$(ts)] ${TMUX_SFT} dead without final/ — abort" >&2
      exit 1
    fi
    sleep 120
  done
  uv run python scripts/lib/ensure_best_final.py "${SFT_OUT}" || true
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/gemma_lora_k${K}_sft_done"
  echo "[$(ts)] SFT done → ${SFT_OUT}/final"
}

run_eval() {
  FLAG_EVAL="${FLAG_DIR}/gemma_lora_k${K}_eval_k${EVAL_K}_started"
  if [[ -f "${FLAG_EVAL}" ]]; then
    echo "[$(ts)] eval already flagged — skip launch"
  else
    tmux kill-session -t "${TMUX_EVAL}" 2>/dev/null || true
    tmux new-session -d -s "${TMUX_EVAL}" bash -lc "
      export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
      cd '${ROOT}'
      export SKIP_LOGIN_CHECK=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
      echo \"[start] Gemma LoRA k=${K} lm_eval k=${EVAL_K} dtype=${DTYPE} \$(date)\"
      MODEL='${SFT_OUT}/final' OUT_ROOT='${EVAL_OUT}' KS='${EVAL_K}' SEEDS='7 42 1234' DTYPE='${DTYPE}' \\
        ./scripts/eval_gsm8k_ksweep_seeds.sh
      echo EXIT:\$?; echo DONE:\$(date)
    "
    date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_EVAL}"
    echo "[$(ts)] launched tmux ${TMUX_EVAL}"
  fi
  while true; do
    local all=1
    for s in "${SEEDS[@]}"; do
      find "${EVAL_OUT}/gsm8k-k${EVAL_K}-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q . || all=0
    done
    [[ "$all" -eq 1 ]] && break
    if ! tmux has-session -t "${TMUX_EVAL}" 2>/dev/null; then
      for s in "${SEEDS[@]}"; do
        find "${EVAL_OUT}/gsm8k-k${EVAL_K}-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q . || {
          echo "[$(ts)] eval dead; missing seed $s" >&2; exit 1; }
      done
      break
    fi
    sleep 120
  done
  uv run python scripts/lib/summarize_gsm8k_ksweep.py --root "${EVAL_OUT}" --model "${SFT_OUT}/final" || true

  SUMMARY_JSON="${FLAG_DIR}/gemma_lora_k${K}_eval_k${EVAL_K}_summary.json"
  export EVAL_OUT SFT_OUT MAX_LENGTH SUMMARY_JSON EVAL_K K FEWSHOT_SEED
  uv run python - <<'PY'
import json, statistics, os
from pathlib import Path
root = Path(os.environ["EVAL_OUT"])
k = int(os.environ["EVAL_K"])
seeds = [7, 42, 1234]
strict, flex = [], []
for seed in seeds:
    shard = root / f"gsm8k-k{k}-s{seed}"
    hits = list(shard.rglob("results_*.json"))
    if not hits:
        raise SystemExit(f"missing results for {shard}")
    metrics = (json.loads(hits[0].read_text()).get("results") or {}).get("gsm8k") or {}
    strict.append(float(metrics["exact_match,strict-match"]))
    flex.append(float(metrics["exact_match,flexible-extract"]))
out = {
    "model": f"{os.environ['SFT_OUT']}/final",
    "train_num_fewshot": int(os.environ["K"]),
    "fewshot_seed": int(os.environ["FEWSHOT_SEED"]),
    "max_length": int(os.environ["MAX_LENGTH"]),
    "eval_k": k,
    "seeds": seeds,
    "n_test": 1319,
    "strict_mean": statistics.mean(strict),
    "strict_std": statistics.stdev(strict) if len(strict) > 1 else 0.0,
    "flex_mean": statistics.mean(flex),
    "flex_std": statistics.stdev(flex) if len(flex) > 1 else 0.0,
    "strict_per_seed": dict(zip(seeds, strict)),
    "flex_per_seed": dict(zip(seeds, flex)),
    "eval_root": str(root),
    "kind": "lora",
}
Path(os.environ["SUMMARY_JSON"]).write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
PY

  # WORKLOG lives on mini1 — push when this chain runs on mini2 (or mini3).
  _hn="$(hostname -s 2>/dev/null || hostname || true)"
  if [[ "${FORCE_MINI1_SYNC:-0}" == "1" || "${_hn}" == *mini2* || "${_hn}" == macmini2* \
     || "${_hn}" == *mini3* || "${_hn}" == macmini3* ]]; then
    MINI1_HOST="${MINI1_HOST:-mini1}"
    MINI1_ROOT="${MINI1_ROOT:-Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain}"
    echo "[$(ts)] syncing Gemma LoRA k=${K} eval → ${MINI1_HOST} WORKLOG …"
    rsync -az "${EVAL_OUT}/" "${MINI1_HOST}:${MINI1_ROOT}/${EVAL_OUT}/" || true
    rsync -az "${SUMMARY_JSON}" "${FLAG_DIR}/gemma_lora_k${K}_sft_recipe.json" \
      "${OPTUNA_OUT}/best.json" \
      "${MINI1_HOST}:${MINI1_ROOT}/${FLAG_DIR}/" 2>/dev/null || true
    ssh -o BatchMode=yes "${MINI1_HOST}" \
      "export PATH=\$HOME/.local/bin:/opt/homebrew/bin:\$PATH
       cd \$HOME/${MINI1_ROOT}
       uv run python scripts/sync_worklog.py final-eval --summary '${SUMMARY_JSON}' && \
       uv run python scripts/sync_worklog.py scores --skip-compare" \
      || echo "[$(ts)] WARN: mini1 WORKLOG sync failed" >&2
  else
    echo "[$(ts)] syncing WORKLOG scores (local) …"
    uv run python scripts/sync_worklog.py final-eval --summary "${SUMMARY_JSON}" || true
    uv run python scripts/sync_worklog.py scores --skip-compare || true
  fi

  echo "[$(ts)] Hub upload Gemma LoRA k=${K} (final/ only — no trial checkpoints) …"
  KIND=lora K="${K}" EVAL_K="${EVAL_K}" FEWSHOT_SEED="${FEWSHOT_SEED}" \
  SFT_OUT="${SFT_OUT}" EVAL_OUT="${EVAL_OUT}" FLAG_DIR="${FLAG_DIR}" \
  HUB_MODEL="${HUB_MODEL}" HUB_DATA="${HUB_DATA}" \
  SUMMARY_JSON="${SUMMARY_JSON}" \
  RECIPE_JSON="${FLAG_DIR}/gemma_lora_k${K}_sft_recipe.json" \
  BEST_JSON="${OPTUNA_OUT}/best.json" \
  OPTUNA_DIR="${OPTUNA_OUT}" \
  HUB_OPTUNA_PREFIX="optuna/gemma-sft-lora-k${K}" \
  TRACKIO_PROJECTS="mathy-gemma-sft-lora" \
  DONE_FLAG="${FLAG_DIR}/gemma_lora_k${K}_hub_upload_done" \
    bash scripts/lib/hub/upload_arm.sh \
    || echo "[$(ts)] WARN: Hub upload failed — re-run upload_arm.sh" >&2

  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/gemma_lora_k${K}_eval_done"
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
echo "[$(ts)] gemma_lora_k${K}_chain STAGE=${STAGE} complete"
