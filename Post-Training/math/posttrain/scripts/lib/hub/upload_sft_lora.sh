#!/usr/bin/env bash
# After full-data LoRA SFT k=0: push adapter to mathy-sft-lora + Mathy/sft/lora-k0/.
# Prefer: KIND=lora K=0 bash scripts/lib/hub/upload_arm.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
KIND=lora K=0 EVAL_K=0 bash scripts/lib/hub/upload_arm.sh
echo "done"
