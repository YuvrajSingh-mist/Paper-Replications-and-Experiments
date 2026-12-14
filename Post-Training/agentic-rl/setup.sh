#!/usr/bin/env bash
# One-shot uv env for OpenEnv + TRL GRPO on Apple Silicon.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "==> host check"
uname_s="$(uname -s)"
uname_m="$(uname -m)"
if [[ "$uname_s" != "Darwin" || "$uname_m" != "arm64" ]]; then
  echo "warning: expected Apple Silicon macOS (Darwin/arm64), got ${uname_s}/${uname_m}" >&2
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "==> installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi
echo "uv: $(uv --version)"

uv python install "$(cat .python-version)"
uv sync

echo
echo "ready:"
echo "  ./scripts/train_sft.sh"
echo "  ./scripts/train_grpo.sh --max-steps 5"
echo "  ./scripts/run_full.sh"
echo "  uv run python -c 'import torch; print(torch.backends.mps.is_available())'"
