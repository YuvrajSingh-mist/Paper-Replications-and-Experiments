#!/usr/bin/env bash
# TermDraw Verifiers + PrimeRL one-shot smoke (6GB laptop friendly).
#
# Usage:
#   export OPENAI_API_KEY=sk-...
#   export PRIME_RL_ROOT=/path/to/prime-rl   # or pass --prime-rl PATH
#   ./speedrun.sh                 # deps + install + dry-run
#   ./speedrun.sh --train         # same, then real 5-step RL
#   ./speedrun.sh --skip-npm      # skip playwright install if already done
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_PKG="${ROOT}/environments/termdraw"
GEVAL_DIR="${ENV_PKG}/termdraw/geval"
RL_TOML="${ROOT}/configs/rl.toml"
RUN_NAME="${RUN_NAME:-termdraw-smoke}"
MAX_STEPS="${MAX_STEPS:-5}"
PRIME_RL_ROOT="${PRIME_RL_ROOT:-}"
DO_TRAIN=0
SKIP_NPM=0
SKIP_DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --train) DO_TRAIN=1 ;;
    --skip-npm) SKIP_NPM=1 ;;
    --skip-dry-run) SKIP_DRY=1 ;;
    --prime-rl)
      [[ $# -ge 2 ]] || { echo "missing path after --prime-rl" >&2; exit 2; }
      PRIME_RL_ROOT="$2"
      shift
      ;;
    --prime-rl=*) PRIME_RL_ROOT="${1#*=}" ;;
    --run-name)
      [[ $# -ge 2 ]] || { echo "missing value after --run-name" >&2; exit 2; }
      RUN_NAME="$2"
      shift
      ;;
    --run-name=*) RUN_NAME="${1#*=}" ;;
    --max-steps)
      [[ $# -ge 2 ]] || { echo "missing value after --max-steps" >&2; exit 2; }
      MAX_STEPS="$2"
      shift
      ;;
    --max-steps=*) MAX_STEPS="${1#*=}" ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "unknown arg: $1 (try --help)" >&2
      exit 2
      ;;
  esac
  shift
done

# --- logging ---------------------------------------------------------------
if [[ -t 1 ]]; then
  C_RESET=$'\033[0m'
  C_BOLD=$'\033[1m'
  C_DIM=$'\033[2m'
  C_CYAN=$'\033[36m'
  C_GREEN=$'\033[32m'
  C_YELLOW=$'\033[33m'
  C_RED=$'\033[31m'
else
  C_RESET= C_BOLD= C_DIM= C_CYAN= C_GREEN= C_YELLOW= C_RED=
fi

ts() { date '+%H:%M:%S'; }
log()  { printf '%s%s%s %s\n' "$C_DIM" "$(ts)" "$C_RESET" "$*"; }
step() { printf '\n%s▶%s %s%s%s\n' "$C_CYAN" "$C_RESET" "$C_BOLD" "$*" "$C_RESET"; }
ok()   { printf '%s✓%s %s\n' "$C_GREEN" "$C_RESET" "$*"; }
warn() { printf '%s!%s %s\n' "$C_YELLOW" "$C_RESET" "$*" >&2; }
die()  { printf '%s✗%s %s\n' "$C_RED" "$C_RESET" "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# --- banner ----------------------------------------------------------------
printf '%s\n' "${C_BOLD}TermDraw × PrimeRL speedrun${C_RESET}"
log "root     = ${ROOT}"
log "env pkg  = ${ENV_PKG}"
log "rl.toml  = ${RL_TOML}"
log "run name = ${RUN_NAME}"
log "max steps= ${MAX_STEPS}"
log "train    = ${DO_TRAIN}"

# --- locate prime-rl -------------------------------------------------------
step "Locate prime-rl checkout"
if [[ -z "${PRIME_RL_ROOT}" ]]; then
  for candidate in \
    "${HOME}/prime-rl" \
    "${HOME}/src/prime-rl" \
    "${HOME}/code/prime-rl" \
    "${HOME}/Data/prime-rl" \
    "${ROOT}/../../prime-rl" \
    "${ROOT}/../../../prime-rl"
  do
    if [[ -f "${candidate}/pyproject.toml" ]] && grep -q 'name = "prime-rl"' "${candidate}/pyproject.toml" 2>/dev/null; then
      PRIME_RL_ROOT="$(cd "$candidate" && pwd)"
      break
    fi
  done
fi
[[ -n "${PRIME_RL_ROOT}" ]] || die "Set PRIME_RL_ROOT or pass --prime-rl /path/to/prime-rl"
[[ -f "${PRIME_RL_ROOT}/pyproject.toml" ]] || die "Not a prime-rl checkout: ${PRIME_RL_ROOT}"
ok "prime-rl @ ${PRIME_RL_ROOT}"

# --- host tools ------------------------------------------------------------
step "Check host tools"
MISSING=()
have uv   || MISSING+=("uv")
have node || MISSING+=("node")
have npm  || MISSING+=("npm")
if ((${#MISSING[@]})); then
  die "Missing tools: ${MISSING[*]}  (install uv + Node.js first)"
fi
ok "uv  $(uv --version 2>/dev/null | head -1)"
ok "node $(node --version)"
ok "npm  $(npm --version)"

if have nvidia-smi; then
  GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1 || true)"
  if [[ -n "${GPU_LINE}" ]]; then
    ok "GPU  ${GPU_LINE}"
  else
    warn "nvidia-smi present but no GPU line (ok for --dry-run)"
  fi
else
  warn "no nvidia-smi — dry-run still works; real RL needs NVIDIA"
fi

# --- secrets ---------------------------------------------------------------
step "Check OPENAI_API_KEY (GEval judge)"
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  die "OPENAI_API_KEY is unset. export OPENAI_API_KEY=... then re-run."
fi
ok "OPENAI_API_KEY is set (${#OPENAI_API_KEY} chars)"

# --- paths -----------------------------------------------------------------
step "Check TermDraw package layout"
[[ -f "${ENV_PKG}/pyproject.toml" ]] || die "missing ${ENV_PKG}/pyproject.toml"
[[ -f "${ENV_PKG}/termdraw/taskset.py" ]] || die "missing taskset.py"
[[ -f "${GEVAL_DIR}/judge.py" ]] || die "missing geval/judge.py"
[[ -f "${GEVAL_DIR}/render_ascii.mjs" ]] || die "missing render_ascii.mjs"
[[ -f "${RL_TOML}" ]] || die "missing ${RL_TOML}"
ok "taskset + geval + rl.toml present"

# --- install taskset into prime-rl -----------------------------------------
step "Install termdraw taskset into prime-rl (editable)"
(
  cd "${PRIME_RL_ROOT}"
  log "uv pip install -e ${ENV_PKG}"
  uv pip install -e "${ENV_PKG}"
)
ok "termdraw editable install done"

step "Verify Python imports inside prime-rl"
(
  cd "${PRIME_RL_ROOT}"
  uv run python - <<'PY'
import importlib
mods = ["termdraw", "termdraw.taskset", "termdraw.geval", "termdraw.parse", "verifiers"]
for m in mods:
    try:
        importlib.import_module(m)
        print(f"  ok  {m}")
    except Exception as e:
        raise SystemExit(f"FAIL import {m}: {e}") from e
from termdraw.parse import extract_ascii_diagram
assert "A" in extract_ascii_diagram("<ascii_diagram>\nA\n</ascii_diagram>")
print("  ok  ascii parse smoke")
import termdraw
assert "TermDrawTaskset" in getattr(termdraw, "__all__", [])
_ = termdraw.TermDrawTaskset
print("  ok  TermDrawTaskset export")
PY
)
ok "imports + parse smoke clean"

# --- playwright / npm ------------------------------------------------------
if [[ "${SKIP_NPM}" == "1" ]]; then
  warn "skipping npm / playwright (--skip-npm)"
else
  step "Install GEval Node deps + Chromium (Playwright)"
  (
    cd "${GEVAL_DIR}"
    log "npm install @ ${GEVAL_DIR}"
    npm install --no-fund --no-audit
    log "npx playwright install chromium"
    npx playwright install chromium
  )
  ok "playwright chromium ready"
fi

[[ -d "${GEVAL_DIR}/node_modules" ]] || die "geval/node_modules missing — re-run without --skip-npm"
ok "node_modules present"

# --- stage HF tasks --------------------------------------------------------
step "Stage public HF tasks cache (for GEval assets)"
STAGE_ROOT="${ROOT}/outputs/tasks_cache"
mkdir -p "${STAGE_ROOT}"
(
  cd "${PRIME_RL_ROOT}"
  STAGE_ROOT="${STAGE_ROOT}" uv run python - <<'PY'
import os
from pathlib import Path
from termdraw.data import load_tasks
root = Path(os.environ["STAGE_ROOT"])
rows = load_tasks(stage_root=root)
assert rows, "no tasks staged"
print(f"  staged {len(rows)} tasks → {root}")
print(f"  first  {rows[0]['path']}  task_dir={rows[0]['task_dir']}")
PY
)
ok "HF public tasks staged under ${STAGE_ROOT}"

# --- prime-rl dry-run ------------------------------------------------------
if [[ "${SKIP_DRY}" == "1" ]]; then
  warn "skipping prime-rl dry-run (--skip-dry-run)"
else
  step "PrimeRL config dry-run (no GPU training)"
  (
    cd "${PRIME_RL_ROOT}"
    log "uv run rl @ ${RL_TOML} --max-steps ${MAX_STEPS} --run.name ${RUN_NAME} --dry-run"
    uv run rl @ "${RL_TOML}" \
      --max-steps "${MAX_STEPS}" \
      --run.name "${RUN_NAME}" \
      --dry-run
  )
  ok "dry-run resolved configs cleanly"
fi

# --- optional real train ---------------------------------------------------
if [[ "${DO_TRAIN}" == "1" ]]; then
  step "PrimeRL RL train (${MAX_STEPS} steps) — live GEval + GPU"
  (
    cd "${PRIME_RL_ROOT}"
    log "uv run rl @ ${RL_TOML} --max-steps ${MAX_STEPS} --run.name ${RUN_NAME}"
    uv run rl @ "${RL_TOML}" \
      --max-steps "${MAX_STEPS}" \
      --run.name "${RUN_NAME}"
  )
  ok "train finished"
else
  log "tip: add --train to run ${MAX_STEPS} real RL steps after dry-run"
fi

# --- done ------------------------------------------------------------------
printf '\n%s%s%s\n' "$C_GREEN" "$C_BOLD" "speedrun complete"
log "prime-rl : ${PRIME_RL_ROOT}"
log "taskset  : termdraw (editable)"
log "config   : ${RL_TOML}"
log "next     : ./speedrun.sh --prime-rl ${PRIME_RL_ROOT} --train"
echo
