#!/usr/bin/env bash
# mini2: after Optuna best.json → full-FT → final lm_eval at EVAL_K.
# Prefer queue_ft_kshot_optuna.sh to start Optuna. This chains the rest.
#
#   K=3 FEWSHOT_SEED=7 MAX_LENGTH=2048 EVAL_K=3 bash scripts/mini2_chain.sh
#   K=3 MAX_LENGTH=2048 EVAL_K=3 STAGE=eval bash scripts/mini2_chain.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

K="${K:-3}"
FEWSHOT_SEED="${FEWSHOT_SEED:-7}"
MAX_LENGTH="${MAX_LENGTH:?set MAX_LENGTH (e.g. 2048)}"
EVAL_K="${EVAL_K:-$K}"
STAGE="${STAGE:-all}"
OPTUNA_OUT="${OPTUNA_OUT:-outputs/optuna/sft-full-k${K}}"
BEST_JSON="${BEST_JSON:-${OPTUNA_OUT}/best.json}"
FLAG_DIR="${FLAG_DIR:-outputs/handoff}"
SFT_CONFIG_BASE="${SFT_CONFIG_BASE:-configs/sft.yaml}"
# Per-k recipe under outputs/ (rsync excludes outputs/) so parallel Minis don't clobber shared configs/sft.yaml.
SFT_CONFIG="${SFT_CONFIG:-${FLAG_DIR}/sft_k${K}_train.yaml}"
SFT_OUT="${SFT_OUT:-outputs/sft-gsm8k-full-k${K}}"
EVAL_OUT="${EVAL_OUT:-outputs/lm_eval/mathy-sft-full-k${K}-gsm8k-k${EVAL_K}-3seeds}"
TMUX_OPTUNA="${TMUX_OPTUNA:-sft-optuna-k${K}}"
TMUX_SFT="${TMUX_SFT:-sft-full-k${K}}"
TMUX_EVAL="${TMUX_EVAL:-eval-sft-full-k${K}-k${EVAL_K}}"
SEEDS="${SEEDS:-7 42 1234}"
mkdir -p "$FLAG_DIR" "$SFT_OUT" "$EVAL_OUT" outputs/optuna

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

run_eval_stage() {
  echo "[$(ts)] mini2_chain eval: waiting for ${SFT_OUT}/final …"
  while true; do
    if [[ -f "${SFT_OUT}/final/config.json" ]]; then
      break
    fi
    if ! tmux has-session -t "${TMUX_SFT}" 2>/dev/null; then
      [[ -f "${SFT_OUT}/final/config.json" ]] && break
      echo "[$(ts)] ${TMUX_SFT} dead without final/ — abort" >&2
      exit 1
    fi
    sleep 120
  done
  # Same pipeline as k=0: final/ must be best eval_loss ckpt (guards crash-recovery YAML forks).
  uv run python scripts/lib/ensure_best_final.py "${SFT_OUT}" || true
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/ft_k${K}_sft_done"
  echo "[$(ts)] final/ ready — launching k=${EVAL_K} full-test lm_eval"

  FLAG_EVAL_STARTED="${FLAG_DIR}/ft_k${K}_eval_k${EVAL_K}_started"
  if [[ -f "${FLAG_EVAL_STARTED}" ]]; then
    echo "[$(ts)] k=${EVAL_K} eval already flagged — skip launch"
  else
    tmux kill-session -t "${TMUX_EVAL}" 2>/dev/null || true
    tmux new-session -d -s "${TMUX_EVAL}" bash -lc "
      export PATH=\"\$HOME/.local/bin:/opt/homebrew/bin:\$PATH\"
      cd '${ROOT}'
      export SKIP_LOGIN_CHECK=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
      echo \"[start] k${K}-FT final lm_eval k=${EVAL_K} \$(date)\"
      MODEL='${SFT_OUT}/final' OUT_ROOT='${EVAL_OUT}' KS='${EVAL_K}' SEEDS='${SEEDS}' \
        ./scripts/eval_gsm8k_ksweep_seeds.sh
      echo EXIT:\$?
      echo DONE:\$(date)
    "
    date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_EVAL_STARTED}"
    echo "[$(ts)] launched tmux ${TMUX_EVAL}"
  fi

  echo "[$(ts)] waiting for k=${EVAL_K} shards …"
  local seed_arr=(${SEEDS})
  while true; do
    local all=1
    for s in "${seed_arr[@]}"; do
      if ! find "${EVAL_OUT}/gsm8k-k${EVAL_K}-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q .; then
        all=0
        break
      fi
    done
    [[ "$all" -eq 1 ]] && break
    if ! tmux has-session -t "${TMUX_EVAL}" 2>/dev/null; then
      for s in "${seed_arr[@]}"; do
        if ! find "${EVAL_OUT}/gsm8k-k${EVAL_K}-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q .; then
          echo "[$(ts)] eval session dead; missing gsm8k-k${EVAL_K}-s${s}" >&2
          exit 1
        fi
      done
      break
    fi
    sleep 120
  done

  uv run python scripts/lib/summarize_gsm8k_ksweep.py \
    --root "${EVAL_OUT}" --model "${SFT_OUT}/final" || true

  local SUMMARY_JSON="${FLAG_DIR}/ft_k${K}_eval_k${EVAL_K}_summary.json"
  uv run python - <<PY
import json, statistics
from pathlib import Path
root = Path("${EVAL_OUT}")
k = int("${EVAL_K}")
seeds = [int(x) for x in "${SEEDS}".split()]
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
    "model": "${SFT_OUT}/final",
    "train_num_fewshot": int("${K}"),
    "fewshot_seed": int("${FEWSHOT_SEED}"),
    "max_length": int("${MAX_LENGTH}"),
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
Path("${SUMMARY_JSON}").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
PY
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/ft_k${K}_eval_k${EVAL_K}_done"

  # Push answers + summary to mini1 (WORKLOG source of truth) and refresh scores + tags.
  MINI1_HOST="${MINI1_HOST:-mini1}"
  MINI1_ROOT="${MINI1_ROOT:-$HOME/Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain}"
  # On mini1 itself, MINI1_ROOT is local; on mini2, rsync then ssh.
  # Push to mini1 when this host is not the WORKLOG machine (mini1 / Mac-mini).
  _hn="$(hostname -s 2>/dev/null || hostname)"
  if [[ "${FORCE_PUSH_MINI1:-0}" == "1" || "${_hn}" == *mini2* || "${_hn}" == macmini2* ]]; then
    echo "[$(ts)] syncing eval → ${MINI1_HOST} WORKLOG …"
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
  echo "[$(ts)] Hub upload full-FT k=${K} …"
  KIND=full K="${K}" EVAL_K="${EVAL_K}" FEWSHOT_SEED="${FEWSHOT_SEED}" \
  SFT_OUT="${SFT_OUT}" EVAL_OUT="${EVAL_OUT}" FLAG_DIR="${FLAG_DIR}" \
  SUMMARY_JSON="${SUMMARY_JSON}" \
    bash scripts/lib/hub/upload_arm.sh \
    || echo "[$(ts)] WARN: Hub upload failed — will not wipe; re-run upload_arm.sh" >&2
  echo "[$(ts)] mini2_chain eval: done — scores + tags + Hub"
}

if [[ "$STAGE" == "eval" ]]; then
  run_eval_stage
  exit 0
fi

echo "[$(ts)] mini2_chain: waiting for ${BEST_JSON} (k=${K} max=${MAX_LENGTH} eval_k=${EVAL_K}) …"
while [[ ! -f "$BEST_JSON" ]]; do
  if ! tmux has-session -t "${TMUX_OPTUNA}" 2>/dev/null; then
    [[ -f "$BEST_JSON" ]] && break
    echo "[$(ts)] optuna session dead without best.json — abort" >&2
    exit 1
  fi
  sleep 60
done

while tmux has-session -t "${TMUX_OPTUNA}" 2>/dev/null; do
  sleep 30
done

cp "$BEST_JSON" "${FLAG_DIR}/ft_k${K}_optuna_best.json"
echo "[$(ts)] best.json ready:"
cat "$BEST_JSON"

if [[ -f "${FLAG_DIR}/ft_k${K}_sft_started" ]]; then
  echo "[$(ts)] full SFT already flagged — skip launch"
else
  BEST_JSON_PATH="$BEST_JSON" SFT_CONFIG_PATH="$SFT_CONFIG" \
  SFT_CONFIG_BASE_PATH="$SFT_CONFIG_BASE" \
  MAX_LENGTH="$MAX_LENGTH" K="$K" FEWSHOT_SEED="$FEWSHOT_SEED" \
  uv run python - <<'PY'
import json, os
from pathlib import Path
import yaml

best = json.loads(Path(os.environ["BEST_JSON_PATH"]).read_text())
params = best.get("best_params") or best.get("params") or {}
lr = float(params["learning_rate"])
trial_n = best.get("best_trial")
ml = int(os.environ["MAX_LENGTH"])
k = int(os.environ["K"])
fs = int(os.environ["FEWSHOT_SEED"])
base = Path(os.environ["SFT_CONFIG_BASE_PATH"])
cfg_path = Path(os.environ["SFT_CONFIG_PATH"])
cfg = yaml.safe_load(base.read_text())

cfg.setdefault("data", {})
cfg["data"]["num_fewshot"] = k
cfg["data"]["fewshot_seed"] = fs
cfg.setdefault("train", {})
cfg["train"]["learning_rate"] = lr
cfg["train"]["max_length"] = ml
cfg["train"]["packing"] = False if ml >= 2048 else bool(cfg["train"].get("packing", True))
cfg["output_dir"] = f"outputs/sft-gsm8k-full-k{k}"
cfg["after_sft"] = False  # k-shot FT: do not chain legacy LoRA Optuna handoff
run = f"sft-full-gsm8k-k{k}-seed{fs}-lr{lr:.2e}"
if cfg.get("tracking"):
    cfg["tracking"]["run_name"] = run
if cfg.get("wandb"):
    cfg["wandb"]["run_name"] = run

note = {
    "optuna_best_trial": trial_n,
    "optuna_best_params": params,
    "num_fewshot": k,
    "fewshot_seed": fs,
    "max_length": ml,
    "learning_rate": lr,
    "train_config": str(cfg_path),
}
Path(f"outputs/handoff/ft_k{k}_sft_recipe.json").write_text(json.dumps(note, indent=2) + "\n")
cfg_path.parent.mkdir(parents=True, exist_ok=True)
cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"wrote {cfg_path} lr={lr} trial={trial_n} num_fewshot={k} fewshot_seed={fs} max_length={ml}")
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
    echo \"[start] full-FT SFT k=${K} max${MAX_LENGTH} ${RESUME_FLAG} \$(date)\"
    CONFIG='${SFT_CONFIG}' ./run.sh sft ${RESUME_FLAG} 2>&1 | tee '${SFT_OUT}/train_console.log'
    echo EXIT:\$?
    echo DONE:\$(date)
  "
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"${FLAG_DIR}/ft_k${K}_sft_started"
  echo "[$(ts)] launched tmux ${TMUX_SFT}"
fi

if ! pgrep -f "STAGE=eval.*mini2_chain" >/dev/null; then
  K="${K}" FEWSHOT_SEED="${FEWSHOT_SEED}" MAX_LENGTH="${MAX_LENGTH}" EVAL_K="${EVAL_K}" SEEDS="${SEEDS}" STAGE=eval \
    nohup bash scripts/mini2_chain.sh \
    >>"outputs/optuna/mini2_chain_eval_k${K}.log" 2>&1 &
  echo "[$(ts)] armed STAGE=eval pid=$!"
else
  echo "[$(ts)] STAGE=eval already running"
fi

echo "[$(ts)] mini2_chain: full FT path ready; eval_k=${EVAL_K} armed"
