#!/usr/bin/env bash
# GSM8K k=1..5 × few-shot seeds (writes under OUT_ROOT).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

[[ -d .venv ]] || { echo "missing .venv — run: ./setup.sh" >&2; exit 1; }

MODEL="${MODEL:-HuggingFaceTB/SmolLM2-360M-Instruct}"
safe_name="$(basename "${MODEL%/}" | tr '/:' '__')"
OUT_ROOT="${OUT_ROOT:-outputs/lm_eval/${safe_name}-reasoning-gsm8k-k1-5-3seeds}"
SEEDS=(${SEEDS:-7 42 1234})
KS=(${KS:-1 2 3 4 5})
BATCH="${BATCH:-32}"
MAX_GEN="${MAX_GEN:-1024}"
# Optional: DTYPE=bfloat16|float16|float32 (Gemma-3 on MPS needs bf16/fp32; fp16 NaNs)
DTYPE="${DTYPE:-}"

export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p "${OUT_ROOT}"
LOG="${OUT_ROOT}/ksweep_3seeds.log"

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

# Skip only if answers exist AND at least one response is non-empty (guards fp16-NaN empties).
shard_answers_ok() {
  local out="$1"
  local f
  f="$(find "${out}" -name 'answers_gsm8k.json' 2>/dev/null | head -1 || true)"
  [[ -n "$f" ]] || return 1
  python3 - "$f" <<'PY'
import json, sys
p = sys.argv[1]
try:
    data = json.load(open(p))
except Exception:
    raise SystemExit(1)
items = data if isinstance(data, list) else data.get("samples", [])
ok = any(str((x or {}).get("response") or "").strip() for x in items)
raise SystemExit(0 if ok else 1)
PY
}

{
  echo "[$(ts)] start MODEL=${MODEL} OUT_ROOT=${OUT_ROOT} seeds=${SEEDS[*]} ks=${KS[*]} batch=${BATCH} max_gen=${MAX_GEN} dtype=${DTYPE:-auto}"
  for k in "${KS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      shard="gsm8k-k${k}-s${seed}"
      out="${OUT_ROOT}/${shard}"
      if shard_answers_ok "${out}"; then
        echo "[$(ts)] SKIP ${shard} (non-empty answers already present)"
        continue
      fi
      if [[ -d "${out}" ]]; then
        echo "[$(ts)] wiping incomplete/empty ${shard}"
        rm -rf "${out}"
      fi
      echo "======== ${shard} OUT=${out} ========"
      extra=(--num-fewshot "${k}" --fewshot-seed "${seed}" --batch-size "${BATCH}" --log-samples --max-gen-toks "${MAX_GEN}")
      [[ -n "${DTYPE}" ]] && extra+=(--dtype "${DTYPE}")
      TASKS=gsm8k OUT="${out}" ./scripts/evals.sh "${MODEL}" "${extra[@]}"
      echo "======== ${shard} EXIT:$? ========"
    done
  done
  echo "[$(ts)] all shards done"
} 2>&1 | tee -a "${LOG}"
