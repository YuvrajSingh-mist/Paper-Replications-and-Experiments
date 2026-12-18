#!/usr/bin/env bash
# Parent entry: dispatch to setup / data / train / sweep / grpo / eval child scripts.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

usage() {
  cat >&2 <<'EOF'
Usage: ./run.sh <command> [args…]

  setup [--train|--worker|--all]   project .venv via uv (default --train)
  data [prepare flags…]            prefetch GSM8K + write outputs/data/gsm8k/
  sft [sft flags…]                 full-model SFT (configs/sft.yaml)
  sweep [optuna flags…]            Optuna HPO (CONFIG=configs/sft_optuna.yaml)
  grpo [grpo flags…]               GRPO train (configs/grpo.yaml)
  eval [model] [eval flags…]       lm-eval (default model from configs/eval.yaml)
  eval-passk [flags…]              GSM8K pass@k / pass^k (GRPO final test)
  eval-split [model] […]           instruct suite, one process per task
  eval-ksweep […]                  GSM8K k×seed sweep
  audit-gold [flags…]              math-verify gold parse audit (train/test)
  serve-worker […]                 vllm-metal rollout worker
  pipeline [--skip-sft] [--skip-grpo] [--skip-eval]
                                   data → (sft) → (grpo) → (eval-split)

Long jobs: prefer tmux, e.g.
  tmux new-session -d -s sft './run.sh sft'
  # Handoffs: after_sft: true in configs/sft.yaml (or AFTER_SFT=1). Never wait on tmux death.

Trackio: ./run.sh sft|sweep auto-opens http://127.0.0.1:7860/?project=… (tmux session trackio).
Skip with SKIP_TRACKIO_DASH=1. Seeds: configs/*.yaml seed: 42 (SFT also sets data_seed).
EOF
}

need_venv() {
  if [[ ! -x "${ROOT}/.venv/bin/python" ]]; then
    echo "missing .venv — run: ./run.sh setup" >&2
    exit 1
  fi
}

default_model() {
  uv run python - <<'PY'
import yaml
from pathlib import Path
cfg = yaml.safe_load(Path("configs/eval.yaml").read_text()) or {}
print(cfg.get("model") or "HuggingFaceTB/SmolLM2-360M-Instruct")
PY
}

cmd="${1:-}"
if [[ -z "$cmd" || "$cmd" == "-h" || "$cmd" == "--help" ]]; then
  usage
  exit 0
fi
shift || true

case "$cmd" in
  setup)
    exec bash "${ROOT}/setup.sh" "$@"
    ;;
  data|prepare-data|prepare)
    need_venv
    exec bash "${ROOT}/scripts/prepare_data.sh" "$@"
    ;;
  sft|train-sft)
    need_venv
    exec bash "${ROOT}/scripts/train_sft.sh" "$@"
    ;;
  sweep|optuna)
    need_venv
    exec bash "${ROOT}/scripts/sweep.sh" "$@"
    ;;
  grpo|train-grpo)
    need_venv
    exec bash "${ROOT}/scripts/train_grpo.sh" "$@"
    ;;
  eval)
    need_venv
    model=""
    if [[ $# -gt 0 && "$1" != -* ]]; then
      model="$1"
      shift
    else
      model="$(default_model)"
    fi
    exec bash "${ROOT}/scripts/evals.sh" "${model}" "$@"
    ;;
  eval-split)
    need_venv
    model=""
    if [[ $# -gt 0 && "$1" != -* ]]; then
      model="$1"
      shift
    else
      model="$(default_model)"
    fi
    exec bash "${ROOT}/scripts/eval_instruct_split.sh" "${model}" "$@"
    ;;
  eval-ksweep|ksweep)
    need_venv
    exec bash "${ROOT}/scripts/eval_gsm8k_ksweep_seeds.sh" "$@"
    ;;
  eval-passk|passk)
    need_venv
    exec uv run eval-passk --config "${CONFIG:-configs/eval.yaml}" "$@"
    ;;
  audit-gold|gold-audit)
    need_venv
    exec uv run grpo-audit-gold --config "${CONFIG:-configs/grpo.yaml}" "$@"
    ;;
  serve-worker|worker)
    exec bash "${ROOT}/scripts/serve_worker.sh" "$@"
    ;;
  pipeline)
    need_venv
    skip_sft=0
    skip_grpo=0
    skip_eval=0
    for a in "$@"; do
      case "$a" in
        --skip-sft) skip_sft=1 ;;
        --skip-grpo) skip_grpo=1 ;;
        --skip-eval) skip_eval=1 ;;
        -h|--help)
          echo "Usage: ./run.sh pipeline [--skip-sft] [--skip-grpo] [--skip-eval]" >&2
          exit 0
          ;;
        *)
          echo "unknown pipeline flag: $a" >&2
          exit 1
          ;;
      esac
    done
    echo "==> data"
    bash "${ROOT}/scripts/prepare_data.sh"
    if (( ! skip_sft )); then
      echo "==> sft"
      bash "${ROOT}/scripts/train_sft.sh"
    fi
    if (( ! skip_grpo )); then
      echo "==> grpo"
      bash "${ROOT}/scripts/train_grpo.sh"
    fi
    if (( ! skip_eval )); then
      echo "==> eval-split"
      bash "${ROOT}/scripts/eval_instruct_split.sh" "$(default_model)"
    fi
    echo "==> pipeline done"
    ;;
  *)
    echo "unknown command: $cmd" >&2
    usage
    exit 1
    ;;
esac
