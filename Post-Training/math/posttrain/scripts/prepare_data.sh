#!/usr/bin/env bash
# Prefetch GSM8K into the HF cache and write outputs/data/gsm8k/manifest.json.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

[[ -d .venv ]] || { echo "missing .venv — run: ./setup.sh" >&2; exit 1; }

exec uv run python -m data.prepare "$@"
