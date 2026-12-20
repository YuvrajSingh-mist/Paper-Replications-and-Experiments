#!/usr/bin/env bash
# Thin wrapper calling EleutherAI `lm_eval run` directly.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

[[ -d .venv ]] || { echo "missing .venv — run: ./setup.sh" >&2; exit 1; }

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  cat >&2 <<'EOF'
Usage: ./scripts/evals.sh <model> [extra flags…]
  TASKS='gsm8k' OUT=outputs/lm_eval/my-run ./scripts/evals.sh MODEL
  SUITE=math ./scripts/evals.sh MODEL
EOF
  exit 0
fi

MODEL="$1"
shift

SUITE="${SUITE:-instruct}"
TASKS_VAL="${TASKS:-}"
safe_name="$(basename "${MODEL%/}" | tr '/:' '__')"
OUT="${OUT:-outputs/lm_eval/${safe_name}}"
BATCH="${BATCH:-32}"
MAX_GEN="${MAX_GEN:-1024}"
DTYPE="${DTYPE:-}"
SEED="${SEED:-}"
FEWSHOT=""
LOG_SAMPLES=0
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tasks) TASKS_VAL="$2"; shift 2 ;;
    --batch-size) BATCH="$2"; shift 2 ;;
    --max-gen-toks) MAX_GEN="$2"; shift 2 ;;
    --dtype) DTYPE="$2"; shift 2 ;;
    --num-fewshot) FEWSHOT="$2"; shift 2 ;;
    --fewshot-seed|--seed) SEED="$2"; shift 2 ;;
    --log-samples) LOG_SAMPLES=1; shift ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

if [[ -z "${TASKS_VAL}" ]]; then
  if [[ "${SUITE}" == "math" ]]; then
    TASKS_VAL="gsm8k"
  else
    TASKS_VAL="$(grep -vE '^[[:space:]]*(#|$)' src/eval/suites/instruct_tasks.txt | cut -d'|' -f1 | paste -sd, -)"
  fi
fi

# Detect local LoRA adapter dir and pick device/dtype defaults.
eval "$(uv run python - "$MODEL" "$DTYPE" <<'PY'
import json, shlex, sys
from pathlib import Path
import torch

model, dtype = sys.argv[1], sys.argv[2]
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
if not dtype:
    dtype = "float16" if device == "mps" else ("bfloat16" if device == "cuda" else "float32")
p = Path(model)
cfg_p = p / "adapter_config.json"
if p.is_dir() and cfg_p.is_file():
    base = json.loads(cfg_p.read_text())["base_model_name_or_path"]
    model_args = f"pretrained={base},peft={p.resolve()},dtype={dtype},trust_remote_code=True"
else:
    model_args = f"pretrained={model},dtype={dtype},trust_remote_code=True"
print(f"DEVICE={shlex.quote(device)}")
print(f"MODEL_ARGS={shlex.quote(model_args)}")
PY
)"

SYSTEM_PROMPT="You are an assistant expert at solving math problems. Preceding user/assistant turns (if any) are few-shot examples — match their format and style. Think step by step inside <reasoning>...</reasoning>, then put the final numeric answer inside <answer>...</answer>."

export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p "${OUT}"

cmd=(
  uv run lm_eval run
  --model hf
  --model_args "${MODEL_ARGS}"
  --tasks "${TASKS_VAL}"
  --include_path src/eval/tasks
  --device "${DEVICE}"
  --batch_size "${BATCH}"
  --gen_kwargs "max_gen_toks=${MAX_GEN},do_sample=False"
  --apply_chat_template
  --fewshot_as_multiturn
  --system_instruction "${SYSTEM_PROMPT}"
  --output_path "${OUT}"
  --confirm_run_unsafe_code
)
[[ -n "${FEWSHOT}" ]] && cmd+=(--num_fewshot "${FEWSHOT}")
[[ -n "${SEED}" ]] && cmd+=(--seed "${SEED}")
[[ "${LOG_SAMPLES}" == "1" ]] && cmd+=(--log_samples)
[[ ${#EXTRA[@]} -gt 0 ]] && cmd+=("${EXTRA[@]}")

echo "==> ${cmd[*]}"
exec "${cmd[@]}"
