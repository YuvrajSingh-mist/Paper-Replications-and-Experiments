#!/usr/bin/env bash
# Short MPS smoke: a few Wordle GRPO steps via official OpenEnv TextArena client.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export TRL_EXPERIMENTAL_SILENCE=1

OUT="${OUT:-outputs/smoke-wordle-smollm2-360m}"
mkdir -p "$OUT"

echo "==> preflight"
uv run python - <<'PY'
import torch
from textarena_env import TextArenaAction, TextArenaEnv

print("torch", torch.__version__)
print("mps", torch.backends.mps.is_available())
assert torch.backends.mps.is_available(), "MPS required on mini3"

with TextArenaEnv(base_url="https://openenv-wordle.hf.space").sync() as client:
    result = client.reset()
    print("reset ok", result.observation.prompt[:80].replace("\n", " "))
    result = client.step(TextArenaAction(message="[crane]"))
    print("step ok done=", result.done, "reward=", result.reward)
PY

echo "==> train smoke (2 steps)"
exec uv run grpo \
  --config configs/grpo_wordle.yaml \
  --max-steps 2 \
  --output-dir "$OUT" \
  "$@"
