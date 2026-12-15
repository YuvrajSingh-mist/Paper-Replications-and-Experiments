#!/usr/bin/env bash
# Sync posttrain project code/configs from mini1 (source of truth) to other Minis.
# Does NOT wipe remote outputs/ — only refreshes runnable code so sweeps match.
#
#   bash scripts/sync_minis.sh              # mini2 + mini3
#   REMOTES=mini3 bash scripts/sync_minis.sh
#   bash scripts/sync_minis.sh --setup      # also ./setup.sh --train on each remote
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Back-compat: REMOTE=mini2 still works; default syncs both experiment runners.
if [[ -n "${REMOTE:-}" && -z "${REMOTES:-}" ]]; then
  REMOTES="${REMOTE}"
else
  REMOTES="${REMOTES:-mini2 mini3}"
fi
REMOTE_ROOT="${REMOTE_ROOT:-Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain}"
DO_SETUP=0
for a in "$@"; do
  case "$a" in
    --setup) DO_SETUP=1 ;;
    -h|--help) echo "usage: $0 [--setup]  # or REMOTES='mini2 mini3'"; exit 0 ;;
  esac
done

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

sync_one() {
  local host="$1"
  echo "[$(ts)] sync → ${host}:${REMOTE_ROOT}"
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "mkdir -p \$HOME/${REMOTE_ROOT}"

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
    ./ "${host}:$REMOTE_ROOT/"

  ssh -o BatchMode=yes "$host" "mkdir -p \$HOME/${REMOTE_ROOT}/outputs/{handoff,optuna,lm_eval,data_explore}"

  if [[ "$DO_SETUP" -eq 1 ]]; then
    echo "[$(ts)] setup.sh --train on ${host}"
    ssh -o BatchMode=yes "$host" "export PATH=\$HOME/.local/bin:/opt/homebrew/bin:\$PATH
      cd \$HOME/${REMOTE_ROOT} && ./setup.sh --train"
  fi

  echo "[$(ts)] sync ok — verifying key files on ${host}"
  ssh -o BatchMode=yes "$host" "cd \$HOME/${REMOTE_ROOT} && \
    test -f configs/sft_optuna.yaml && test -f src/data/gsm8k.py && \
    test -f scripts/gemma_k0_chain.sh && test -f scripts/gemma_k1_chain.sh && \
    test -f scripts/smollm_k0_chain.sh && test -f scripts/lora_kshot_chain.sh && \
    python3 -c \"import yaml; d=yaml.safe_load(open('configs/sft_optuna.yaml')); print('remote optuna data_overrides=', d.get('trial',{}).get('data_overrides')); print('remote train_overrides=', d.get('trial',{}).get('train_overrides'))\""
}

for host in ${REMOTES}; do
  sync_one "$host"
done
echo "[$(ts)] done — synced: ${REMOTES}"
