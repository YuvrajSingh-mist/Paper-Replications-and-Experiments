#!/usr/bin/env bash
# Poll Optuna study; macOS notify on trial complete / finish / error (Cursor-independent).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
NOTIFY="$ROOT/scripts/lib/notify.sh"
SENTINEL="${SENTINEL:-outputs/optuna/agent_wake.log}"
mkdir -p outputs/optuna
touch "$SENTINEL"

prev_done=0
prev_pruned=0
while true; do
  status="$(uv run python - <<'PY'
import json
import optuna
from pathlib import Path

db = Path("outputs/optuna/sft-gsm8k-lr.db")
name = "sft-gsm8k-lr-bs4-bf16-sub2k"
target = 8
out = Path("outputs/optuna/sft-gsm8k-lr")
if not db.exists():
    print("WAITING")
    raise SystemExit(0)
s = optuna.load_study(study_name=name, storage=f"sqlite:///{db}")
done = sum(1 for t in s.trials if t.state == optuna.trial.TrialState.COMPLETE)
pruned = sum(1 for t in s.trials if t.state == optuna.trial.TrialState.PRUNED)
running = [t for t in s.trials if t.state == optuna.trial.TrialState.RUNNING]
best = s.best_value if done else None
best_lr = (s.best_params or {}).get("learning_rate") if done else None
r = running[0] if running else None
rinfo = f"trial-{r.number}:lr={r.params.get('learning_rate')}" if r else "none"
print(f"STATUS done={done} pruned={pruned} running={rinfo} target={target} best={best} best_lr={best_lr}")
if done + pruned >= target and not running:
    payload = {
        "best_trial": s.best_trial.number if s.best_trial else None,
        "best_value": s.best_value if s.best_trial else None,
        "best_params": s.best_params if s.best_trial else {},
        "best_learning_rate": best_lr,
        "n_trials_complete": done,
        "n_trials_pruned": pruned,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "best.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("COMPLETE")
PY
)" || {
    bash "$NOTIFY" "posttrain Optuna ERROR" "monitor poll failed — check outputs/optuna/monitor.log"
    echo "AGENT_LOOP_WAKE_optuna {\"prompt\":\"Optuna monitor ERROR while polling study. Diagnose.\"}" | tee -a "$SENTINEL"
    sleep 180
    continue
  }
  echo "$(date '+%Y-%m-%dT%H:%M:%S%z') $status"
  if echo "$status" | grep -q COMPLETE; then
    best_lr="$(echo "$status" | sed -n 's/.*best_lr=\([^ ]*\).*/\1/p' | head -1)"
    best="$(echo "$status" | sed -n 's/.*best=\([^ ]*\).*/\1/p' | head -1)"
    bash "$NOTIFY" "posttrain Optuna DONE" "best lr=${best_lr} eval_loss=${best} → outputs/optuna/sft-gsm8k-lr/best.json"
    echo "AGENT_LOOP_WAKE_optuna {\"prompt\":\"Optuna sweep COMPLETE. Summarize all trials, best LR, logs/Trackio.\"}" | tee -a "$SENTINEL"
    break
  fi
  done_n="$(echo "$status" | sed -n 's/.*done=\([0-9]*\).*/\1/p' | head -1)"
  pruned_n="$(echo "$status" | sed -n 's/.*pruned=\([0-9]*\).*/\1/p' | head -1)"
  if [[ -n "${done_n:-}" && "$done_n" -gt "$prev_done" ]]; then
    bash "$NOTIFY" "posttrain Optuna" "trial complete — done=${done_n}/8 best_lr=$(echo "$status" | sed -n 's/.*best_lr=\([^ ]*\).*/\1/p')"
    echo "AGENT_LOOP_WAKE_optuna {\"prompt\":\"Optuna progress: done=${done_n}. Report status.\"}" | tee -a "$SENTINEL"
    prev_done="$done_n"
  fi
  if [[ -n "${pruned_n:-}" && "$pruned_n" -gt "$prev_pruned" ]]; then
    bash "$NOTIFY" "posttrain Optuna" "trial pruned — pruned=${pruned_n} done=${done_n:-?}/8"
    prev_pruned="$pruned_n"
  fi
  sleep 180
done
