#!/usr/bin/env bash
# Full-model local GRPO (default: configs/grpo.yaml).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.wandb.ai}"
export WANDB_PROJECT="${WANDB_PROJECT:-smollm-gsm8k-grpo}"

exec uv run grpo --config "${CONFIG:-configs/grpo.yaml}" "$@"
