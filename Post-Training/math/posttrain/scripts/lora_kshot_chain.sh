#!/usr/bin/env bash
# After LoRA Optuna best.json → full-data LoRA SFT → lm_eval at EVAL_K.
#   K=3 MAX_LENGTH=2048 EVAL_K=3 bash scripts/lora_kshot_chain.sh
#   STAGE=eval K=3 … bash scripts/lora_kshot_chain.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
K="${K:-3}"
FEWSHOT_SEED="${FEWSHOT_SEED:-7}"
MAX_LENGTH="${MAX_LENGTH:?set MAX_LENGTH}"
EVAL_K="${EVAL_K:-$K}"
STAGE="${STAGE:-all}"
# Match Optuna --output-root naming (sft-gsm8k-lora-k*); keep legacy symlink fallback.
OPTUNA_OUT="${OPTUNA_OUT:-outputs/optuna/sft-gsm8k-lora-k${K}}"
BEST_JSON="${BEST_JSON:-${OPTUNA_OUT}/best.json}"
if [[ ! -e "$OPTUNA_OUT" && -d "outputs/optuna/sft-lora-k${K}" ]]; then
  OPTUNA_OUT="outputs/optuna/sft-lora-k${K}"
  BEST_JSON="${OPTUNA_OUT}/best.json"
fi
FLAG_DIR="${FLAG_DIR:-outputs/handoff}"
SFT_CONFIG="${SFT_CONFIG:-${FLAG_DIR}/sft_lora_k${K}_train.yaml}"
SFT_OUT="${SFT_OUT:-outputs/sft-lora-gsm8k-full-k${K}}"
EVAL_OUT="${EVAL_OUT:-outputs/lm_eval/mathy-sft-lora-k${K}-gsm8k-k${EVAL_K}-3seeds}"
TMUX_OPTUNA="${TMUX_OPTUNA:-sft-optuna-lora-k${K}}"
TMUX_SFT="${TMUX_SFT:-sft-lora-full-k${K}}"
TMUX_EVAL="${TMUX_EVAL:-eval-sft-lora-k${K}-k${EVAL_K}}"
SEEDS="${SEEDS:-7 42 1234}"
HUB_MODEL="${HUB_MODEL:-YuvrajSingh9886/mathy-sft-lora-k${K}}"
mkdir -p "$FLAG_DIR" "$SFT_OUT" "$EVAL_OUT" outputs/optuna
ts(){ date '+%Y-%m-%dT%H:%M:%S%z'; }
# Hostname for mini1 sync decisions (must be set under `set -u`).
_hn="$(hostname -s 2>/dev/null || hostname || true)"
_hn="${_hn:-}"

run_eval_stage() {
  echo "[$(ts)] lora_chain eval: waiting for ${SFT_OUT}/final …"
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
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/lora_k${K}_sft_done"
  FLAG_EVAL_STARTED="${FLAG_DIR}/lora_k${K}_eval_k${EVAL_K}_started"
  if [[ -f "${FLAG_EVAL_STARTED}" ]]; then
    echo "[$(ts)] eval already flagged — skip launch"
  else
    tmux kill-session -t "${TMUX_EVAL}" 2>/dev/null || true
    tmux new-session -d -s "${TMUX_EVAL}" bash -lc "
      export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
      cd '${ROOT}'
      export SKIP_LOGIN_CHECK=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
      echo \"[start] LoRA-k${K} final lm_eval k=${EVAL_K} \$(date)\"
      MODEL='${SFT_OUT}/final' OUT_ROOT='${EVAL_OUT}' KS='${EVAL_K}' SEEDS='${SEEDS}' DTYPE='${DTYPE:-float16}' \
        ./scripts/eval_gsm8k_ksweep_seeds.sh
      echo EXIT:\$?; echo DONE:\$(date)
    "
    date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_EVAL_STARTED}"
    echo "[$(ts)] launched tmux ${TMUX_EVAL}"
  fi
  local seed_arr=(${SEEDS})
  while true; do
    local all=1
    for s in "${seed_arr[@]}"; do
      find "${EVAL_OUT}/gsm8k-k${EVAL_K}-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q . || all=0
    done
    [[ "$all" -eq 1 ]] && break
    if ! tmux has-session -t "${TMUX_EVAL}" 2>/dev/null; then
      for s in "${seed_arr[@]}"; do
        find "${EVAL_OUT}/gsm8k-k${EVAL_K}-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q . || {
          echo "[$(ts)] eval dead; missing seed $s" >&2; exit 1; }
      done
      break
    fi
    sleep 120
  done
  uv run python scripts/lib/summarize_gsm8k_ksweep.py --root "${EVAL_OUT}" --model "${SFT_OUT}/final" || true
  SUMMARY_JSON="${FLAG_DIR}/lora_k${K}_eval_k${EVAL_K}_summary.json"
  uv run python - <<PY
import json, statistics
from pathlib import Path
root = Path("${EVAL_OUT}"); k = int("${EVAL_K}")
seeds = [int(x) for x in "${SEEDS}".split()]
strict, flex = [], []
for seed in seeds:
    hits = list((root / f"gsm8k-k{k}-s{seed}").rglob("results_*.json"))
    metrics = (json.loads(hits[0].read_text()).get("results") or {}).get("gsm8k") or {}
    strict.append(float(metrics["exact_match,strict-match"]))
    flex.append(float(metrics["exact_match,flexible-extract"]))
out = {
    "model": "${SFT_OUT}/final", "train_num_fewshot": int("${K}"), "eval_k": k,
    "fewshot_seed": int("${FEWSHOT_SEED}"), "max_length": int("${MAX_LENGTH}"),
    "seeds": seeds, "strict_mean": statistics.mean(strict),
    "strict_std": statistics.stdev(strict) if len(strict)>1 else 0.0,
    "flex_mean": statistics.mean(flex),
    "flex_std": statistics.stdev(flex) if len(flex)>1 else 0.0,
    "strict_per_seed": dict(zip(seeds, strict)), "flex_per_seed": dict(zip(seeds, flex)),
    "eval_root": str(root), "kind": "lora",
}
Path("${SUMMARY_JSON}").write_text(json.dumps(out, indent=2)+"\n")
print(json.dumps(out, indent=2))
PY
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/lora_k${K}_eval_k${EVAL_K}_done"

  # Refresh WORKLOG scores + tag counts (push to mini1 when running on mini2).
  MINI1_HOST="${MINI1_HOST:-mini1}"
  MINI1_ROOT="${MINI1_ROOT:-$HOME/Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain}"
  _hn="$(hostname -s 2>/dev/null || hostname)"
  if [[ "${FORCE_PUSH_MINI1:-0}" == "1" || "${_hn}" == *mini2* || "${_hn}" == macmini2* ]]; then
    echo "[$(ts)] syncing LoRA eval → ${MINI1_HOST} WORKLOG …"
    rsync -az "${EVAL_OUT}/" "${MINI1_HOST}:${MINI1_ROOT}/${EVAL_OUT}/" || true
    scp -q "${SUMMARY_JSON}" "${MINI1_HOST}:${MINI1_ROOT}/${SUMMARY_JSON}" || true
    ssh "${MINI1_HOST}" "cd '${MINI1_ROOT}' && \
      uv run python scripts/sync_worklog.py final-eval --summary '${SUMMARY_JSON}' && \
      uv run python scripts/sync_worklog.py scores --skip-compare" \
      || echo "[$(ts)] WARN: mini1 WORKLOG sync failed" >&2
  else
    uv run python scripts/sync_worklog.py final-eval --summary "${SUMMARY_JSON}" || true
    uv run python scripts/sync_worklog.py scores --skip-compare || true
  fi

  # Always upload final/ + logs + eval + optuna + Trackio (no mid-run checkpoint-*).
  echo "[$(ts)] Hub upload LoRA k=${K} …"
  KIND=lora K="${K}" EVAL_K="${EVAL_K}" FEWSHOT_SEED="${FEWSHOT_SEED}" \
  SFT_OUT="${SFT_OUT}" EVAL_OUT="${EVAL_OUT}" FLAG_DIR="${FLAG_DIR}" \
  SUMMARY_JSON="${SUMMARY_JSON}" HUB_MODEL="${HUB_MODEL}" \
    bash scripts/lib/hub/upload_arm.sh \
    || echo "[$(ts)] WARN: Hub upload failed — will not wipe; re-run upload_arm.sh" >&2
  echo "[$(ts)] lora_chain eval done — scores + tags + Hub"
}

if [[ "$STAGE" == "eval" ]]; then run_eval_stage; exit 0; fi

echo "[$(ts)] lora_chain: waiting for ${BEST_JSON} …"
while [[ ! -f "$BEST_JSON" ]]; do
  if ! tmux has-session -t "${TMUX_OPTUNA}" 2>/dev/null; then
    [[ -f "$BEST_JSON" ]] && break
    echo "[$(ts)] optuna dead without best.json — abort" >&2; exit 1
  fi
  sleep 60
done
while tmux has-session -t "${TMUX_OPTUNA}" 2>/dev/null; do sleep 30; done
cp "$BEST_JSON" "${FLAG_DIR}/lora_k${K}_optuna_best.json"
echo "[$(ts)] best.json ready:"; cat "$BEST_JSON"

if [[ -f "${FLAG_DIR}/lora_k${K}_sft_started" ]]; then
  echo "[$(ts)] LoRA SFT already flagged — skip launch"
else
  BEST_JSON_PATH="$BEST_JSON" SFT_CONFIG_PATH="$SFT_CONFIG" \
  MAX_LENGTH="$MAX_LENGTH" K="$K" FEWSHOT_SEED="$FEWSHOT_SEED" \
  SFT_OUT_DIR="$SFT_OUT" HUB_MODEL="$HUB_MODEL" \
  uv run python - <<'PY'
import json, os
from pathlib import Path
import yaml
best = json.loads(Path(os.environ["BEST_JSON_PATH"]).read_text())
params = best.get("best_params") or {}
lr = float(params["learning_rate"])
r = int(params.get("lora_r", 16))
alpha = int(params.get("lora_alpha", 128))
ml = int(os.environ["MAX_LENGTH"]); k = int(os.environ["K"]); fs = int(os.environ["FEWSHOT_SEED"])
cfg = yaml.safe_load(Path("configs/sft.yaml").read_text())
cfg.setdefault("data", {})
cfg["data"]["num_fewshot"] = k
cfg["data"]["fewshot_seed"] = fs
cfg.setdefault("train", {})
cfg["train"]["learning_rate"] = lr
cfg["train"]["max_length"] = ml
cfg["train"]["packing"] = False
cfg["train"]["per_device_train_batch_size"] = 1
cfg["train"]["per_device_eval_batch_size"] = 1
cfg["train"]["gradient_accumulation_steps"] = 2
cfg["output_dir"] = os.environ["SFT_OUT_DIR"]
cfg["after_sft"] = False
cfg["hub_model_id"] = os.environ["HUB_MODEL"]
lora = cfg.setdefault("lora", {})
lora["enabled"] = True
lora["r"] = r
lora["alpha"] = alpha
lora["hub_model_id"] = os.environ["HUB_MODEL"]
run = f"sft-lora-gsm8k-k{k}-seed{fs}-lr{lr:.2e}-r{r}-a{alpha}"
if cfg.get("tracking"):
    cfg["tracking"]["run_name"] = run
    cfg["tracking"]["project"] = lora.get("tracking_project") or "mathy-sft-lora"
if cfg.get("wandb"):
    cfg["wandb"]["run_name"] = run
note = {
    "optuna_best_trial": best.get("best_trial"),
    "optuna_best_params": params,
    "num_fewshot": k, "fewshot_seed": fs, "max_length": ml,
    "learning_rate": lr, "lora_r": r, "lora_alpha": alpha,
    "train_config": os.environ["SFT_CONFIG_PATH"], "kind": "lora",
}
Path(f"outputs/handoff/lora_k{k}_sft_recipe.json").write_text(json.dumps(note, indent=2)+"\n")
Path(os.environ["SFT_CONFIG_PATH"]).write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"wrote LoRA train cfg lr={lr} r={r} alpha={alpha} k={k} max={ml}")
PY
  tmux kill-session -t "${TMUX_SFT}" 2>/dev/null || true
  RESUME_FLAG=""
  if compgen -G "${SFT_OUT}/checkpoint-*" > /dev/null; then
    RESUME_FLAG="--resume"
    echo "[$(ts)] checkpoints under ${SFT_OUT} — launching with --resume"
  fi
  tmux new-session -d -s "${TMUX_SFT}" bash -lc "
    export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
    cd '${ROOT}'
    export SKIP_LOGIN_CHECK=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
    echo \"[start] LoRA full-data SFT k=${K} ${RESUME_FLAG} \$(date)\"
    CONFIG='${SFT_CONFIG}' ./run.sh sft ${RESUME_FLAG} 2>&1 | tee '${SFT_OUT}/train_console.log'
    echo EXIT:\$?; echo DONE:\$(date)
  "
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/lora_k${K}_sft_started"
  echo "[$(ts)] launched tmux ${TMUX_SFT}"
fi

if ! pgrep -f "STAGE=eval.*lora_kshot_chain" >/dev/null; then
  K="$K" FEWSHOT_SEED="$FEWSHOT_SEED" MAX_LENGTH="$MAX_LENGTH" EVAL_K="$EVAL_K" SEEDS="$SEEDS" STAGE=eval \
    nohup bash scripts/lora_kshot_chain.sh >>"outputs/optuna/lora_chain_eval_k${K}.log" 2>&1 &
  echo "[$(ts)] armed STAGE=eval pid=$!"
fi
echo "[$(ts)] lora_chain: Optuna→LoRA-SFT→eval_k=${EVAL_K} armed"
