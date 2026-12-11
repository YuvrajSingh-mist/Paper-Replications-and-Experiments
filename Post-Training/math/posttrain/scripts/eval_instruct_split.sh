#!/usr/bin/env bash
# Instruct-suite eval as one process per task (frees MPS between shards).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  cat >&2 <<'EOF'
Usage: ./scripts/eval_instruct_split.sh <model> [extra flags…]
  SMOKE=1 ./scripts/eval_instruct_split.sh MODEL
EOF
  exit 0
fi

MODEL="$1"
shift

extra=()
if [[ $# -gt 0 ]]; then
  extra=("$@")
fi
if [[ "${SMOKE:-0}" == "1" ]]; then
  if [[ ${#extra[@]} -gt 0 ]]; then
    extra=(--limit 8 "${extra[@]}")
  else
    extra=(--limit 8)
  fi
fi

safe_name="$(basename "${MODEL%/}" | tr '/:' '__')"
base_out="${OUT_BASE:-outputs/lm_eval/${safe_name}}"
mkdir -p "${base_out}"

BATCH="${BATCH:-8}"
shards=(
  "ifeval|ifeval|1|-"
  "hellaswag|hellaswag|0|-"
  "arc_easy|arc_easy|0|-"
  "arc_challenge|arc_challenge|0|-"
  "piqa|piqa|0|-"
  "gsm8k|gsm8k|1|1"
)

echo "==> split instruct eval (lm-eval)"
echo "    model:    ${MODEL}"
echo "    base:     ${base_out}"
echo "    extra:    ${extra[*]:-(none)}"
echo "    batch:    ${BATCH}"
echo "    details:  ifeval + gsm8k only"

for spec in "${shards[@]}"; do
  IFS='|' read -r name tasks log_flag few <<< "${spec}"
  out="${base_out}/${name}"
  echo
  echo "======== shard=${name}  TASKS=${tasks}  OUT=${out}  batch=${BATCH}  log_samples=${log_flag} ========"
  mkdir -p "${out}"
  flags=(--batch-size "${BATCH}" --tasks "${tasks}")
  if [[ ${#extra[@]} -gt 0 ]]; then
    flags+=("${extra[@]}")
  fi
  if [[ "${log_flag}" == "1" ]]; then
    flags+=(--log-samples)
  fi
  if [[ "${few}" != "-" ]]; then
    flags+=(--num-fewshot "${few}")
  fi
  OUT="${out}" ./scripts/evals.sh "${MODEL}" "${flags[@]}"
  echo "======== shard=${name} done ========"
done

echo
echo "==> all shards finished under ${base_out}/"
