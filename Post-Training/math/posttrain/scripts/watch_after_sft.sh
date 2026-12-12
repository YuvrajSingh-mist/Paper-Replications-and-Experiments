#!/usr/bin/env bash
# Backup handoff: fire after_sft when full SFT is done — keyed off train.log + final/,
# NEVER off tmux session death or in-repo notify scripts (those stalled a real run).
#
#   tmux new-session -d -s sft-handoff './scripts/watch_after_sft.sh'
#
# Prefer AFTER_SFT=1 on the train launch (train_sft.sh chains after_sft on success).
# This watcher is the safety net if that was forgotten.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SFT_OUT="${SFT_OUT:-outputs/sft-gsm8k-full}"
FLAG="${SFT_OUT}/.after_sft_started"
LOCK="${SFT_OUT}/.after_sft.lock"
LOG="${SFT_OUT}/train.log"
FINAL="${SFT_OUT}/final"
POLL_SEC="${POLL_SEC:-60}"

_notify() {
  if command -v posttrain-notify >/dev/null 2>&1; then
    posttrain-notify "$@" || true
  elif [[ -x "${HOME}/.local/bin/posttrain-notify" ]]; then
    "${HOME}/.local/bin/posttrain-notify" "$@" || true
  fi
}

_sft_done() {
  [[ -d "$FINAL" ]] || return 1
  [[ -f "$LOG" ]] || return 1
  grep -q 'trainer.train() done' "$LOG" 2>/dev/null || return 1
  grep -q 'done →' "$LOG" 2>/dev/null || return 1
  return 0
}

mkdir -p "$SFT_OUT"
echo "watch_after_sft: polling ${LOG} every ${POLL_SEC}s (log+final, not tmux)"

while true; do
  if _sft_done; then
    # flock: single fire even if multiple watchers / AFTER_SFT race
    exec 9>"$LOCK"
    if ! flock -n 9; then
      echo "watch_after_sft: another handoff holds the lock — exiting"
      exit 0
    fi
    if [[ -f "$FLAG" ]]; then
      echo "watch_after_sft: already started ($(cat "$FLAG" 2>/dev/null || true)) — exiting"
      exit 0
    fi
    date -u +'%Y-%m-%dT%H:%M:%SZ' >"$FLAG"
    _notify 'SFT complete' 'watch_after_sft → Hub upload + LoRA Optuna'
    echo "watch_after_sft: firing scripts/after_sft.sh"
    bash scripts/after_sft.sh >>"${SFT_OUT}/after_sft.log" 2>&1
    exit $?
  fi
  sleep "$POLL_SEC"
done
