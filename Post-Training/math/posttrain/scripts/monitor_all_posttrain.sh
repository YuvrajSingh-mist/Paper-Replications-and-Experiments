#!/usr/bin/env bash
# Heartbeat for active Mathy arms: mini1 k=1 Optuna+chain, mini2 k=3 Optuna+chain.
#   tmux new -d -s monitor-posttrain 'bash scripts/monitor_all_posttrain.sh'
# Env: POLL_S=300 (default 5m), REMOTE=mini2
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

POLL_S="${POLL_S:-300}"
REMOTE="${REMOTE:-mini2}"
FLAG="${FLAG:-outputs/handoff}"
LOG="${LOG:-${FLAG}/monitor_posttrain.log}"
HB="${HB:-${FLAG}/monitor_heartbeat}"
mkdir -p "$FLAG"

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }
log() { echo "[$(ts)] $*" | tee -a "$LOG"; }

pct_from() {
  local f="$1"
  [[ -f "$f" ]] || { echo "?"; return; }
  tr '\r' '\n' <"$f" 2>/dev/null | grep -oE '[0-9]+%\|' | tail -1 | tr -d '|' || echo "?"
}

n=0
log "monitor start POLL_S=${POLL_S} (mini1 k1 + mini2 k3)"
while true; do
  n=$((n + 1))
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"$HB"

  # --- mini1 ---
  o4=0; tmux has-session -t sft-optuna-k1 2>/dev/null && o4=1
  c4=0; tmux has-session -t chain-ft-k1 2>/dev/null && c4=1
  s4=0; tmux has-session -t sft-full-k1 2>/dev/null && s4=1
  e4=0; tmux has-session -t eval-sft-full-k1-k1 2>/dev/null && e4=1
  b4=0; [[ -f outputs/optuna/sft-gsm8k-lr-k1/best.json ]] && b4=1
  p4=$(pct_from outputs/optuna/sft-gsm8k-lr-k1-console.log)
  if [[ "$p4" == "?" ]]; then
    last_trial=$(ls -d outputs/optuna/sft-gsm8k-lr-k1/trial-* 2>/dev/null | tail -1 || true)
    if [[ -n "${last_trial:-}" ]]; then
      p4=$(pct_from "${last_trial}/train.log")
    fi
  fi
  oom4=0
  grep -q 'OutOfMemoryError\|Insufficient Memory' outputs/optuna/sft-gsm8k-lr-k1-console.log 2>/dev/null && oom4=1

  # --- mini2 ---
  m2=$(ssh -o BatchMode=yes -o ConnectTimeout=12 "$REMOTE" "export PATH=\$HOME/.local/bin:/opt/homebrew/bin:\$PATH
R=\$HOME/Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain
cd \"\$R\" || exit 1
o3=0; tmux has-session -t sft-optuna-k3 2>/dev/null && o3=1
c3=0; tmux has-session -t chain-ft-k3 2>/dev/null && c3=1
s3=0; tmux has-session -t sft-full-k3 2>/dev/null && s3=1
e3=0; tmux has-session -t eval-sft-full-k3-k3 2>/dev/null && e3=1
b3=0; test -f outputs/optuna/sft-gsm8k-lr-k3/best.json && b3=1
p3='?'
if test -f outputs/optuna/sft-gsm8k-lr-k3-console.log; then
  p3=\$(tr '\\r' '\\n' < outputs/optuna/sft-gsm8k-lr-k3-console.log 2>/dev/null | grep -oE '[0-9]+%\\|' | tail -1 | tr -d '|' || echo '?')
fi
# also peek live pane progress via tmux if needed
echo \"o3=\$o3 c3=\$c3 s3=\$s3 e3=\$e3 b3=\$b3 p3=\$p3\"" 2>/dev/null || echo "SSH_FAIL")

  line="hb#$n m1: optuna-k1=$o4 chain=$c4 sft=$s4 eval=$e4 best=$b4 pct=${p4} oom=$oom4 | m2: $m2"
  log "$line"
  echo "$line" >"${FLAG}/monitor_heartbeat_line"

  if [[ "$oom4" -eq 1 && "$o4" -eq 0 ]]; then
    log "ALERT mini1 k1 OOM and optuna session dead"
  fi
  if echo "$m2" | grep -q SSH_FAIL; then
    log "WARN mini2 ssh failed"
  fi

  # pull mini2 best.json when ready
  if [[ -f "${FLAG}/ft_k3_optuna_best.json" ]]; then
    :
  elif echo "$m2" | grep -q 'b3=1'; then
    scp -o BatchMode=yes \
      "${REMOTE}:~/Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain/outputs/optuna/sft-gsm8k-lr-k3/best.json" \
      "${FLAG}/ft_k3_optuna_best.json" 2>/dev/null && log "pulled mini2 k3 best.json" || true
  fi

  sleep "$POLL_S"
done
