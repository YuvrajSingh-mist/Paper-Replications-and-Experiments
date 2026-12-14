#!/usr/bin/env bash
# Hub uploads / scrub.
#   ./scripts/hub.sh trackio|sft-lora|lora-optuna|data-explore|organize|scrub-ft-kgt0|upload-arm […]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
cmd="${1:-}"; shift || true
case "$cmd" in
  trackio) exec bash scripts/lib/hub/upload_trackio.sh "$@" ;;
  sft-lora) exec bash scripts/lib/hub/upload_sft_lora.sh "$@" ;;
  lora-optuna) exec bash scripts/lib/hub/upload_lora_optuna.sh "$@" ;;
  data-explore) exec bash scripts/lib/hub/upload_data_explore.sh "$@" ;;
  organize) exec bash scripts/lib/hub/organize_mathy_hub.sh "$@" ;;
  scrub-ft-kgt0) exec bash scripts/hub_scrub_ft_kgt0.sh "$@" ;;
  upload-arm) exec bash scripts/lib/hub/upload_arm.sh "$@" ;;
  *) echo "usage: $0 {trackio|sft-lora|lora-optuna|data-explore|organize|scrub-ft-kgt0|upload-arm}" >&2; exit 2 ;;
esac
