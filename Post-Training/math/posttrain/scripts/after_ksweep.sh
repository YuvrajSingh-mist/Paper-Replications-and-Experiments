#!/usr/bin/env bash
# Post k×seed sweep: aggregate tables → HF upload → tmux Optuna LR sweep.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
NOTIFY="$ROOT/scripts/lib/notify.sh"
OUT_ROOT="${OUT_ROOT:-outputs/lm_eval/SmolLM2-360M-Instruct-reasoning-gsm8k-k1-5-3seeds}"
LM_EVAL_ROOT="${LM_EVAL_ROOT:-outputs/lm_eval}"

bash "$NOTIFY" "posttrain ksweep" "eval sweep done — aggregating + starting Optuna"

echo "==> aggregate SUMMARY + WORKLOG"
uv run python scripts/aggregate_gsm8k_ksweep.py --root "${OUT_ROOT}" --write-worklog

echo "==> HF upload lm-eval artifacts"
uv run eval-push --root "${LM_EVAL_ROOT}"

echo "==> start Optuna LR sweep (tmux sft-optuna)"
tmux kill-session -t sft-optuna 2>/dev/null || true
tmux kill-session -t optuna-monitor 2>/dev/null || true
mkdir -p outputs/optuna
tmux new-session -d -s sft-optuna \
  "cd '${ROOT}' && bash scripts/sweep_sft_lr.sh 2>&1 | tee outputs/optuna/sweep.log; ec=\$?; if [[ \$ec -eq 0 ]]; then bash scripts/lib/notify.sh 'posttrain Optuna' 'sweep process exit 0'; else bash scripts/lib/notify.sh 'posttrain Optuna ERROR' \"sweep exit \$ec — check outputs/optuna/sweep.log\"; fi; sleep 60"
tmux new-session -d -s optuna-monitor \
  "cd '${ROOT}' && bash scripts/monitor_optuna.sh 2>&1 | tee -a outputs/optuna/monitor.log"
echo "tmux sft-optuna + optuna-monitor launched"
bash "$NOTIFY" "posttrain Optuna" "sweep + monitor started in tmux"

tmux ls | rg 'sft-optuna|optuna-monitor|gsm8k' || true
