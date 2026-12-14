#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
echo "3.12" > .python-version
uv python install 3.12
uv sync
echo "ready: ./scripts/train_sft.sh | ./scripts/train_grpo.sh | ./scripts/fetch_rollouts.sh"
