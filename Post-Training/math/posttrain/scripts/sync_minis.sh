#!/usr/bin/env bash
# Sync posttrain project code/configs to mini2 (mini1 = this machine = source of truth).
# Does NOT wipe remote outputs/ — only refreshes runnable code so sweeps match.
#
#   bash scripts/sync_minis.sh
#   bash scripts/sync_minis.sh --setup   # also ./setup.sh --train on mini2
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

REMOTE="${REMOTE:-mini2}"
REMOTE_ROOT="${REMOTE_ROOT:-Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain}"
DO_SETUP=0
for a in "$@"; do
  case "$a" in
    --setup) DO_SETUP=1 ;;
    -h|--help) echo "usage: $0 [--setup]"; exit 0 ;;
  esac
done

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

echo "[$(ts)] sync → ${REMOTE}:${REMOTE_ROOT}"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "mkdir -p \$HOME/${REMOTE_ROOT}"

# Code + configs only (keep remote outputs/optuna/lm_eval intact).
rsync -az --delete \
  --exclude '.venv/' \
  --exclude 'outputs/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  --exclude '.git/' \
  --exclude '.DS_Store' \
  ./ "${REMOTE}:$REMOTE_ROOT/"

# Ensure handoff/optuna dirs exist on remote.
ssh -o BatchMode=yes "$REMOTE" "mkdir -p \$HOME/${REMOTE_ROOT}/outputs/{handoff,optuna,lm_eval,data_explore}"

if [[ "$DO_SETUP" -eq 1 ]]; then
  echo "[$(ts)] setup.sh --train on ${REMOTE}"
  ssh -o BatchMode=yes "$REMOTE" "export PATH=\$HOME/.local/bin:/opt/homebrew/bin:\$PATH
    cd \$HOME/${REMOTE_ROOT} && ./setup.sh --train"
fi

echo "[$(ts)] sync ok — verifying key files"
ssh -o BatchMode=yes "$REMOTE" "cd \$HOME/${REMOTE_ROOT} && \
  test -f configs/sft_optuna.yaml && test -f src/data/gsm8k.py && test -f scripts/queue_ft_kshot_optuna.sh && \
  python3 -c \"import yaml; d=yaml.safe_load(open('configs/sft_optuna.yaml')); print('remote optuna data_overrides=', d.get('trial',{}).get('data_overrides')); print('remote train_overrides=', d.get('trial',{}).get('train_overrides'))\""
echo "[$(ts)] done"
