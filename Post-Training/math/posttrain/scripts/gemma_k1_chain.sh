#!/usr/bin/env bash
# Gemma-3-270m-it full-FT k=1 (mini3): fresh Optuna → full-FT → eval → WORKLOG + Hub.
# Same shape as gemma_k0_chain / lora_kshot_chain. Does NOT reuse k=0 best.json / LR.
#
#   STAGE=all|optuna|sft|eval bash scripts/gemma_k1_chain.sh
#   WAIT_K0=1 STAGE=all bash scripts/gemma_k1_chain.sh   # after k=0 eval done
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAGE="${STAGE:-all}"
WAIT_K0="${WAIT_K0:-0}"
MODEL="${MODEL:-$HOME/models/gemma-3-270m-it}"
SEEDS=(${SEEDS:-7 42 1234})
# Gemma-3 on MPS: float16 → NaN logits / empty gens; force bf16 for evals.
DTYPE="${DTYPE:-bfloat16}"
# k=1 (few-shot demos in train): longer context, packing off — same policy as SmolLM/LoRA k=1.
MAX_LENGTH="${MAX_LENGTH:-1024}"
PACKING="${PACKING:-0}"
K=1
EVAL_K="${EVAL_K:-1}"
FEWSHOT_SEED="${FEWSHOT_SEED:-7}"
FLAG_DIR="${FLAG_DIR:-outputs/handoff}"
SFT_BASE_YAML="${SFT_BASE_YAML:-${FLAG_DIR}/gemma_sft_k1_base.yaml}"
SFT_TRAIN_YAML="${SFT_TRAIN_YAML:-${FLAG_DIR}/gemma_sft_k1_train.yaml}"
# Dedicated k=1 Optuna study — never gemma-sft-gsm8k-lr-k0.
OPTUNA_OUT="${OPTUNA_OUT:-outputs/optuna/gemma-sft-gsm8k-lr-k1}"
SFT_OUT="${SFT_OUT:-outputs/sft-gemma-gsm8k-full-k1}"
EVAL_OUT="${EVAL_OUT:-outputs/lm_eval/mathy-gemma-sft-full-k1-gsm8k-k1-3seeds}"
HUB_MODEL="${HUB_MODEL:-YuvrajSingh9886/mathy-gemma-sft-k1}"
HUB_DATA="${HUB_DATA:-YuvrajSingh9886/Mathy}"
TMUX_OPTUNA="${TMUX_OPTUNA:-gemma-optuna-k1}"
TMUX_SFT="${TMUX_SFT:-gemma-sft-full-k1}"
TMUX_EVAL="${TMUX_EVAL:-eval-gemma-sft-full-k1}"
TMUX_WAIT_K0="${TMUX_WAIT_K0:-wait-gemma-k0}"

mkdir -p "$FLAG_DIR" "$SFT_OUT" "$EVAL_OUT" "$OPTUNA_OUT" outputs/optuna
ts(){ date '+%Y-%m-%dT%H:%M:%S%z'; }

# Hard guard: never point this chain at k=0 Optuna artifacts.
case "${OPTUNA_OUT}" in
  *lr-k0*|*pack512*|*/gemma-sft-gsm8k-lr-k0)
    echo "[$(ts)] REFUSE: OPTUNA_OUT=${OPTUNA_OUT} looks like k=0 — set a k=1 path" >&2
    exit 2
    ;;
esac
if [[ -f outputs/optuna/gemma-sft-gsm8k-lr-k0/best.json ]]; then
  # Presence is fine on disk; we must not read it.
  :
fi

wait_k0_done() {
  echo "[$(ts)] gemma_k1: waiting for k=0 chain (flag ${FLAG_DIR}/gemma_k0_eval_done) …"
  while true; do
    [[ -f "${FLAG_DIR}/gemma_k0_eval_done" ]] && break
    # If k=0 waiter died without flag, don't hang forever once SFT+eval artifacts exist.
    if ! tmux has-session -t "${TMUX_WAIT_K0}" 2>/dev/null \
       && ! tmux has-session -t gemma-sft-full-k0 2>/dev/null \
       && ! tmux has-session -t gemma-optuna-k0 2>/dev/null \
       && ! tmux has-session -t eval-gemma-sft-full-k0 2>/dev/null; then
      if [[ -f outputs/sft-gemma-gsm8k-full-k0/final/config.json ]]; then
        local n=0
        for s in "${SEEDS[@]}"; do
          find outputs/lm_eval/mathy-gemma-sft-full-k0-gsm8k-k0-3seeds/gsm8k-k0-s${s} \
            -name 'answers_gsm8k.json' 2>/dev/null | grep -q . && n=$((n + 1)) || true
        done
        if [[ "$n" -eq 3 ]]; then
          echo "[$(ts)] k=0 sessions gone + eval shards 3/3 — proceed without flag" 
          break
        fi
      fi
      echo "[$(ts)] WARN: no k=0 sessions and no gemma_k0_eval_done yet — still waiting" >&2
    fi
    sleep 180
  done
  echo "[$(ts)] k=0 done — starting k=1 (fresh Optuna)"
}

write_base_yaml() {
  local pack_yaml="false"
  [[ "${PACKING}" == "1" || "${PACKING}" == "true" ]] && pack_yaml="true"
  cat >"$SFT_BASE_YAML" <<YAML
# Gemma-3-270m-it SFT base (k=1 Optuna / full-FT). Fresh LR search — not k=0 best.json.
model_name: ${MODEL}
output_dir: ${SFT_OUT}
seed: 42
hub_model_id: ${HUB_MODEL}
after_sft: false
tracking:
  backend: trackio
  project: mathy-gemma-sft
  run_name: gemma-sft-full-gsm8k-k1
  space_id: YuvrajSingh9886/mathy-trackio
  also_wandb: false
wandb:
  project: mathy-gemma-sft
  entity: null
  run_name: gemma-sft-full-gsm8k-k1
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
  learning_rate: 0.0001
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
  packing: ${pack_yaml}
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
  echo "[$(ts)] wrote ${SFT_BASE_YAML} (k=${K} max_length=${MAX_LENGTH} packing=${pack_yaml})"
}

run_optuna() {
  write_base_yaml
  # Only skip if THIS k=1 study already finished — never fall back to k=0 best.json.
  if [[ -f "${OPTUNA_OUT}/best.json" && "${FORCE_FRESH_OPTUNA:-0}" != "1" ]]; then
    echo "[$(ts)] Optuna k=1 best.json present — skip sweep (set FORCE_FRESH_OPTUNA=1 to redo)"
    return 0
  fi
  if [[ "${FORCE_FRESH_OPTUNA:-0}" == "1" ]]; then
    echo "[$(ts)] FORCE_FRESH_OPTUNA=1 — wiping ${OPTUNA_OUT} (+ db/console)"
    rm -rf "${OPTUNA_OUT}"
    rm -f "${OPTUNA_OUT}.db" "${OPTUNA_OUT}-console.log"
    mkdir -p "${OPTUNA_OUT}"
  fi

  local pack_flag="--no-packing"
  [[ "${PACKING}" == "1" || "${PACKING}" == "true" ]] && pack_flag="--packing"

  tmux kill-session -t "${TMUX_OPTUNA}" 2>/dev/null || true
  tmux new-session -d -s "${TMUX_OPTUNA}" bash -lc "
    export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
    cd '${ROOT}'
    export SKIP_LOGIN_CHECK=1 SKIP_TRACKIO_DASH=1
    export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
    # Prefer token file / env if present (mini3 Hub auth).
    [[ -f \"\$HOME/.cache/huggingface/token\" ]] && export HF_TOKEN=\"\$(cat \"\$HOME/.cache/huggingface/token\")\" HUGGING_FACE_HUB_TOKEN=\"\$HF_TOKEN\"
    echo \"[start] Gemma Optuna k=1 max${MAX_LENGTH} ${pack_flag} FRESH (not k=0 LR) \$(date)\"
    CONFIG=configs/sft_optuna.yaml ./run.sh sweep \\
      --base-config '${SFT_BASE_YAML}' \\
      --num-fewshot ${K} --fewshot-seed ${FEWSHOT_SEED} --max-length ${MAX_LENGTH} ${pack_flag} \\
      --study-name gemma-sft-gsm8k-lr-k1 \\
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
  # Sanity: refuse if someone symlinked k0 best into place.
  if grep -q 'gemma-sft-gsm8k-lr-k0\|"num_fewshot": 0' "${OPTUNA_OUT}/best.json" 2>/dev/null; then
    # num_fewshot may not be in best.json; still block obvious k0 study names in path refs.
    if grep -q 'gemma-sft-gsm8k-lr-k0' "${OPTUNA_OUT}/best.json" 2>/dev/null; then
      echo "[$(ts)] REFUSE: ${OPTUNA_OUT}/best.json references k=0 study" >&2
      exit 2
    fi
  fi
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/gemma_k1_optuna_done"
  echo "[$(ts)] Optuna k=1 done → ${OPTUNA_OUT}/best.json"
  uv run python scripts/sync_worklog.py optuna \
    --best "${OPTUNA_OUT}/best.json" --max-length "${MAX_LENGTH}" --eval-k "${EVAL_K}" \
    || true
}

build_train_yaml_from_best() {
  uv run python - <<PY
import json, yaml
from pathlib import Path
best_path = Path("${OPTUNA_OUT}/best.json")
k0 = Path("outputs/optuna/gemma-sft-gsm8k-lr-k0/best.json")
if best_path.resolve() == k0.resolve():
    raise SystemExit("REFUSE: refusing to train from k=0 best.json")
best = json.loads(best_path.read_text())
params = best.get("best_params") or best.get("params") or best.get("optuna_best_params") or {}
if "learning_rate" not in params and best.get("learning_rate") is None:
    raise SystemExit(f"REFUSE: no learning_rate in {best_path} (keys={list(best.keys())})")
lr = float(params.get("learning_rate") or best.get("learning_rate"))
base = yaml.safe_load(Path("${SFT_BASE_YAML}").read_text())
pack = "${PACKING}" in ("1", "true", "True")
base["train"]["learning_rate"] = lr
base["train"]["max_length"] = int(${MAX_LENGTH})
base["train"]["packing"] = pack
base["data"]["num_fewshot"] = int(${K})
base["data"]["fewshot_seed"] = int(${FEWSHOT_SEED})
base["output_dir"] = "${SFT_OUT}"
base["hub_model_id"] = "${HUB_MODEL}"
base["tracking"]["run_name"] = "gemma-sft-full-gsm8k-k1"
Path("${SFT_TRAIN_YAML}").write_text(yaml.safe_dump(base, sort_keys=False))
recipe = {
  "optuna_best": best,
  "optuna_path": str(best_path),
  "learning_rate": lr,
  "max_length": int(${MAX_LENGTH}),
  "packing": pack,
  "num_fewshot": int(${K}),
  "fewshot_seed": int(${FEWSHOT_SEED}),
  "train_config": "${SFT_TRAIN_YAML}",
  "model_name": "${MODEL}",
  "kind": "full",
  "reused_k0_best": False,
}
Path("${FLAG_DIR}/gemma_k1_sft_recipe.json").write_text(json.dumps(recipe, indent=2))
print("lr", lr, "max_length", ${MAX_LENGTH}, "k", ${K}, "packing", pack, "→", "${SFT_TRAIN_YAML}")
PY
}

run_sft() {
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
      [[ -f \"\$HOME/.cache/huggingface/token\" ]] && export HF_TOKEN=\"\$(cat \"\$HOME/.cache/huggingface/token\")\" HUGGING_FACE_HUB_TOKEN=\"\$HF_TOKEN\"
      echo \"[start] Gemma full-FT k=1 max${MAX_LENGTH} (LR from k=1 Optuna only) ${RESUME_FLAG} \$(date)\"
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
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/gemma_k1_sft_done"
  echo "[$(ts)] SFT done → ${SFT_OUT}/final"
}

run_eval() {
  FLAG_EVAL="${FLAG_DIR}/gemma_k1_eval_started"
  if [[ -f "${FLAG_EVAL}" ]]; then
    echo "[$(ts)] eval already flagged — skip launch"
  else
    tmux kill-session -t "${TMUX_EVAL}" 2>/dev/null || true
    tmux new-session -d -s "${TMUX_EVAL}" bash -lc "
      export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
      cd '${ROOT}'
      export SKIP_LOGIN_CHECK=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
      echo \"[start] Gemma full-FT k=1 lm_eval k=${EVAL_K} \$(date)\"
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

  SUMMARY_JSON="${FLAG_DIR}/gemma_k1_eval_k${EVAL_K}_summary.json"
  export EVAL_OUT SFT_OUT MAX_LENGTH SUMMARY_JSON EVAL_K K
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
    "fewshot_seed": 7,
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
    "kind": "full",
}
Path(os.environ["SUMMARY_JSON"]).write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
PY

  # Push eval + flags to mini1 (WORKLOG source of truth) when running on mini3.
  _hn="$(hostname -s 2>/dev/null || hostname || true)"
  if [[ "${FORCE_MINI1_SYNC:-0}" == "1" || "${_hn}" == *mini3* || "${_hn}" == macmini3* ]]; then
    MINI1_HOST="${MINI1_HOST:-mini1}"
    MINI1_ROOT="${MINI1_ROOT:-Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain}"
    echo "[$(ts)] syncing Gemma k=1 eval → ${MINI1_HOST} WORKLOG …"
    rsync -az "${EVAL_OUT}/" "${MINI1_HOST}:${MINI1_ROOT}/${EVAL_OUT}/" || true
    rsync -az "${SUMMARY_JSON}" "${FLAG_DIR}/gemma_k1_sft_recipe.json" \
      "${OPTUNA_OUT}/best.json" \
      "${MINI1_HOST}:${MINI1_ROOT}/${FLAG_DIR}/" 2>/dev/null || true
    ssh -o BatchMode=yes "${MINI1_HOST}" \
      "export PATH=\$HOME/.local/bin:/opt/homebrew/bin:\$PATH
       cd \$HOME/${MINI1_ROOT}
       uv run python scripts/sync_worklog.py final-eval --summary '${SUMMARY_JSON}' && \
       uv run python scripts/sync_worklog.py scores --skip-compare" \
      || echo "[$(ts)] WARN: mini1 WORKLOG sync failed" >&2
  else
    uv run python scripts/sync_worklog.py final-eval --summary "${SUMMARY_JSON}" || true
    uv run python scripts/sync_worklog.py scores --skip-compare || true
  fi

  echo "[$(ts)] Hub upload full-FT k=1 (final/ only — no trial checkpoints) …"
  KIND=full K=1 EVAL_K="${EVAL_K}" FEWSHOT_SEED="${FEWSHOT_SEED}" \
  SFT_OUT="${SFT_OUT}" EVAL_OUT="${EVAL_OUT}" FLAG_DIR="${FLAG_DIR}" \
  HUB_MODEL="${HUB_MODEL}" HUB_DATA="${HUB_DATA}" \
  SUMMARY_JSON="${SUMMARY_JSON}" \
  RECIPE_JSON="${FLAG_DIR}/gemma_k1_sft_recipe.json" \
  BEST_JSON="${OPTUNA_OUT}/best.json" \
  OPTUNA_DIR="${OPTUNA_OUT}" \
  HUB_OPTUNA_PREFIX="optuna/gemma-sft-full-k1" \
  TRACKIO_PROJECTS="mathy-gemma-sft" \
  DONE_FLAG="${FLAG_DIR}/gemma_k1_hub_upload_done" \
    bash scripts/lib/hub/upload_arm.sh \
    || echo "[$(ts)] WARN: Hub upload failed — re-run upload_arm.sh" >&2

  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/gemma_k1_eval_done"
  echo "[$(ts)] post-SFT eval done — WORKLOG + Hub updated"
}

case "$STAGE" in
  all)
    [[ "${WAIT_K0}" == "1" ]] && wait_k0_done
    run_optuna
    run_sft
    run_eval
    ;;
  optuna) run_optuna ;;
  sft) run_sft ;;
  eval) run_eval ;;
  wait-k0) wait_k0_done ;;
  *) echo "unknown STAGE=$STAGE (all|optuna|sft|eval|wait-k0)" >&2; exit 1 ;;
esac
echo "[$(ts)] gemma_k1_chain STAGE=${STAGE} complete"
