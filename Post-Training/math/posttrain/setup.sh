#!/usr/bin/env bash
# Bootstrap a project-local .venv via uv (no system-wide pip installs).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MODE="train"
for arg in "$@"; do
  case "$arg" in
    --worker) MODE="worker" ;;
    --all) MODE="all" ;;
    --train) MODE="train" ;;
    -h|--help)
      cat >&2 <<'EOF'
Usage: ./setup.sh [--train | --worker | --all]

  --train   (default) create .venv with uv sync (TRL, lm-eval, Optuna, Trackio)
  --worker  install vllm-metal for GRPO rollout Macs
  --all     both on one machine
EOF
      exit 0
      ;;
    *)
      echo "unknown arg: $arg (use --train | --worker | --all)" >&2
      exit 1
      ;;
  esac
done

need_train=0
need_worker=0
case "$MODE" in
  train) need_train=1 ;;
  worker) need_worker=1 ;;
  all) need_train=1; need_worker=1 ;;
esac

echo "==> host"
uname_s="$(uname -s)"
uname_m="$(uname -m)"
echo "    $(uname -a)"
if [[ "$uname_s" != "Darwin" || "$uname_m" != "arm64" ]]; then
  echo "warning: tuned for Apple Silicon (Darwin/arm64); got ${uname_s}/${uname_m}" >&2
fi

path_prepend() {
  local d="$1"
  [[ -d "$d" ]] || return 0
  case ":${PATH}:" in
    *":${d}:"*) ;;
    *) export PATH="${d}:${PATH}" ;;
  esac
}

# uv may land in any of these after a fresh install
path_prepend "${HOME}/.local/bin"
path_prepend "${HOME}/.cargo/bin"
path_prepend "/opt/homebrew/bin"
path_prepend "/usr/local/bin"

ensure_uv() {
  if command -v uv >/dev/null 2>&1; then
    echo "uv: $(uv --version) @ $(command -v uv)"
    return
  fi
  if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required to install uv" >&2
    exit 1
  fi
  echo "==> installing uv (user install → ~/.local/bin)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  path_prepend "${HOME}/.local/bin"
  path_prepend "${HOME}/.cargo/bin"
  command -v uv >/dev/null 2>&1 || {
    echo "uv install failed; see https://docs.astral.sh/uv/" >&2
    exit 1
  }
  echo "uv: $(uv --version)"
}

setup_train() {
  echo "==> trainer env (project .venv only — never system Python)"
  ensure_uv
  if [[ ! -f .python-version ]]; then
    echo "3.12" > .python-version
  fi
  local pyver
  pyver="$(tr -d '[:space:]' < .python-version)"
  echo "    python ${pyver} via uv"
  uv python install "${pyver}"
  # Isolates deps under ${ROOT}/.venv; editable install of this package
  UV_PROJECT_ENVIRONMENT="${ROOT}/.venv" uv sync --python "${pyver}"

  local vpy="${ROOT}/.venv/bin/python"
  if [[ ! -x "$vpy" ]]; then
    echo "expected ${vpy} after uv sync" >&2
    exit 1
  fi
  echo "    venv: ${ROOT}/.venv"
  echo "    python: $(uv run python -c 'import sys; print(sys.executable)')"

  # Check via sys.prefix / unresolved executable: uv's .venv/bin/python is often a
  # symlink into ~/.local/share/uv/python/*, so Path.resolve() alone looks "outside" .venv.
  UV_PROJECT_ENVIRONMENT="${ROOT}/.venv" uv run python - <<'PY'
import importlib
import sys
from pathlib import Path

prefix = Path(sys.prefix).resolve()
exe_raw = Path(sys.executable)
ok = prefix.name == ".venv" or ".venv" in prefix.parts or ".venv" in exe_raw.parts
if not ok:
    raise SystemExit(
        f"refusing non-venv interpreter: executable={exe_raw} prefix={prefix}"
    )
for mod in ("torch", "transformers", "trl", "datasets", "lm_eval", "optuna", "trackio", "yaml"):
    importlib.import_module(mod)
print("imports ok:", ", ".join(["torch", "trl", "lm_eval", "optuna", "trackio"]))
PY

  echo
  echo "ready (always use uv run / scripts — they target .venv):"
  echo "  ./run.sh data"
  echo "  ./run.sh sft --max-steps 2"
  echo "  ./run.sh eval --limit 8"
  echo "  ./run.sh grpo --max-steps 1 --skip-initial-sync"
}

setup_worker() {
  echo "==> worker env (vllm-metal) for remote GRPO rollouts"
  ensure_uv
  # Always refresh from upstream install.sh → ~/.venv-vllm-metal (tracks latest
  # vllm-metal nightly / release). Brew formula can lag; do not short-circuit.
  echo "installing/upgrading via https://github.com/vllm-project/vllm-metal install.sh"
  curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash
  if command -v brew >/dev/null 2>&1; then
    if ! brew tap | grep -q '^vllm-project/vllm-metal$'; then
      brew tap vllm-project/vllm-metal https://github.com/vllm-project/vllm-metal || true
    fi
    # Optional brew formula — best-effort; venv from install.sh is the runtime we use.
    brew upgrade vllm-project/vllm-metal/vllm-metal 2>/dev/null \
      || brew install vllm-project/vllm-metal/vllm-metal 2>/dev/null \
      || true
  fi

  mkdir -p "${HOME}/grpo_adapters/default/grpo"
  echo
  if [[ -f "${HOME}/.venv-vllm-metal/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/.venv-vllm-metal/bin/activate"
    python -c "import importlib.metadata as m; print('vllm-metal', m.version('vllm-metal'), 'vllm', m.version('vllm'))" \
      || true
  fi
  echo "worker ready: ./run.sh serve-worker"
  echo "edit configs/grpo.yaml workers[] (host / user / url) for this LAN"
  echo "note: Ray DP/PP in vllm-metal rejects LoRA — GRPO LoRA stay on our HTTP workers + rsync reload"
}

if (( need_train )); then setup_train; fi
if (( need_worker )); then setup_worker; fi

echo
echo "==> done (${MODE})"
echo "configs: configs/sft.yaml | configs/sft_optuna.yaml | configs/grpo.yaml | configs/eval.yaml"
