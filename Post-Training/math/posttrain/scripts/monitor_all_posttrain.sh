#!/usr/bin/env bash
# Heartbeat for live Mathy arms (mini1 LoRA-k1 eval, mini2 LoRA-k3 train, mini3 Gemma).
#   tmux new -d -s monitor-posttrain 'bash scripts/monitor_all_posttrain.sh'
# Env: POLL_S=180 (default 3m), REMOTE2=mini2, REMOTE3=mini3
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

POLL_S="${POLL_S:-180}"
REMOTE2="${REMOTE2:-mini2}"
REMOTE3="${REMOTE3:-mini3}"
FLAG="${FLAG:-outputs/handoff}"
LOG="${LOG:-${FLAG}/monitor_posttrain.log}"
HB="${HB:-${FLAG}/monitor_heartbeat}"
mkdir -p "$FLAG"

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }
log() { echo "[$(ts)] $*" | tee -a "$LOG"; }

last_gen_pct() {
  local f="$1"
  [[ -f "$f" ]] || { echo "?"; return; }
  python3 - "$f" <<'PY' 2>/dev/null || echo "?"
import sys
p = sys.argv[1]
d = open(p, "rb").read().decode("utf-8", "replace").replace("\r", "\n")
pct = "?"
for line in d.split("\n"):
    if "Running generate" in line and "%" in line:
        # e.g. 17%|...
        for tok in line.split():
            if tok.endswith("%") and tok[:-1].replace(".", "").isdigit():
                pct = tok
            elif "|" in tok and tok.split("|", 1)[0].endswith("%"):
                pct = tok.split("|", 1)[0]
print(pct)
PY
}

last_train_pct() {
  local f="$1"
  [[ -f "$f" ]] || { echo "?"; return; }
  python3 - "$f" <<'PY' 2>/dev/null || echo "?"
import sys, re
p = sys.argv[1]
d = open(p, "rb").read().decode("utf-8", "replace").replace("\r", "\n")
pct = "?"
for line in d.split("\n"):
    m = re.search(r"(\d+%)\|", line)
    if m:
        pct = m.group(1)
print(pct)
PY
}

ssh_q() {
  local host="$1"
  shift
  ssh -o BatchMode=yes -o ConnectTimeout=12 "$host" "$@" 2>/dev/null || echo "SSH_FAIL"
}

n=0
log "monitor start POLL_S=${POLL_S} (smollm k=0 Optuna/FT | lora k=3 train | gemma baselines)"
while true; do
  n=$((n + 1))
  date -u +'%Y-%m-%dT%H:%M:%SZ' >"$HB"

  # --- mini1: SmolLM2 k=0 Optuna → full-FT (plus finished LoRA k=1 eval) ---
  o1=0; tmux has-session -t smollm-optuna-k0 2>/dev/null && o1=1
  w1=0; tmux has-session -t wait-smollm-k0 2>/dev/null && w1=1
  s1=0; tmux has-session -t smollm-sft-full-k0 2>/dev/null && s1=1
  best1=0; [[ -f outputs/optuna/sft-full-k0-pack512/best.json ]] && best1=1
  p1="?"
  if [[ -f outputs/optuna/sft-full-k0-pack512-console.log ]]; then
    p1=$(python3 -c 'import re;d=open("outputs/optuna/sft-full-k0-pack512-console.log","rb").read().decode("utf-8","replace").replace(chr(13),chr(10)); xs=re.findall(r"([0-9]+%)\|", d); print(xs[-1] if xs else "?")' 2>/dev/null || echo "?")
  fi
  lora1=0
  for s in 7 42 1234; do
    find "outputs/lm_eval/mathy-sft-lora-k1-gsm8k-k1-3seeds/gsm8k-k1-s${s}" -name 'answers_gsm8k.json' 2>/dev/null | grep -q . && lora1=$((lora1 + 1)) || true
  done

  # --- mini2: LoRA k=3 train + wait ---
  m2=$(ssh_q "$REMOTE2" 'export PATH=$HOME/.local/bin:/opt/homebrew/bin:$PATH
R=$HOME/Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain
cd "$R" || exit 1
t=0; tmux has-session -t sft-lora-full-k3 2>/dev/null && t=1
w=0; tmux has-session -t wait-lora-k3 2>/dev/null && w=1
alive=0; pgrep -f "sft_lora_k3_train|sft-lora-gsm8k-full-k3" >/dev/null 2>&1 && alive=1
pct="?"
if test -f outputs/sft-lora-gsm8k-full-k3/train_console.log; then
  pct=$(python3 -c "import re;d=open(\"outputs/sft-lora-gsm8k-full-k3/train_console.log\",\"rb\").read().decode(\"utf-8\",\"replace\").replace(chr(13),chr(10));
print(re.findall(r\"([0-9]+%)\\|\", d)[-1] if re.findall(r\"([0-9]+%)\\|\", d) else \"?\")")
fi
final=0; test -f outputs/sft-lora-gsm8k-full-k3/final/adapter_config.json -o -f outputs/sft-lora-gsm8k-full-k3/final/config.json && final=1
echo "tmux_sft=$t wait=$w alive=$alive pct=$pct final=$final"')

  # --- mini3: Gemma baselines ---
  m3=$(ssh_q "$REMOTE3" 'export PATH=$HOME/.local/bin:/opt/homebrew/bin:$PATH
R=$HOME/Data/Paper-Replications-and-Experiments/Post-Training/math/posttrain
cd "$R" || exit 1
g=0; tmux has-session -t gemma-base-k015 2>/dev/null && g=1
w=0; tmux has-session -t wait-gemma-k0 2>/dev/null && w=1
alive=0; pgrep -f "gemma-3-270m-it-reasoning-gsm8k|dtype bfloat16" >/dev/null 2>&1 && alive=1
pct="?"
logf=outputs/lm_eval/gemma-3-270m-it-reasoning-gsm8k-k0-1-3-5-3seeds/ksweep_3seeds.log
if test -f "$logf"; then
  pct=$(python3 -c "import re;d=open(\"outputs/lm_eval/gemma-3-270m-it-reasoning-gsm8k-k0-1-3-5-3seeds/ksweep_3seeds.log\",\"rb\").read().decode(\"utf-8\",\"replace\").replace(chr(13),chr(10)); xs=[l for l in d.split(chr(10)) if \"Running generate\" in l]; print(re.findall(r\"([0-9]+%)\\|\", xs[-1])[-1] if xs and re.findall(r\"([0-9]+%)\\|\", xs[-1]) else \"?\")")
fi
done=0
root=outputs/lm_eval/gemma-3-270m-it-reasoning-gsm8k-k0-1-3-5-3seeds
for k in 0 1 3 5; do
  for s in 7 42 1234; do
    find "$root/gsm8k-k${k}-s${s}" -name answers_gsm8k.json 2>/dev/null | grep -q . && done=$((done+1)) || true
  done
done
echo "tmux_base=$g wait=$w alive=$alive pct=$pct shards=$done/12"')

  line="hb#$n m1: k0_optuna=$o1 wait=$w1 sft=$s1 best=$best1 pct=${p1} lora_k1_eval=${lora1}/3 | m2: $m2 | m3: $m3"
  log "$line"
  echo "$line" >"${FLAG}/monitor_heartbeat_line"

  if echo "$m2" | grep -q SSH_FAIL; then log "WARN mini2 ssh failed"; fi
  if echo "$m3" | grep -q SSH_FAIL; then log "WARN mini3 ssh failed"; fi
  if [[ "$best1" -eq 0 && "$o1" -eq 0 && "$w1" -eq 1 ]]; then log "ALERT mini1 k=0 Optuna down before best.json"; fi
  if echo "$m2" | grep -q 'alive=0' && echo "$m2" | grep -q 'final=0'; then log "ALERT mini2 LoRA-k3 train not alive"; fi
  if echo "$m3" | grep -q 'alive=0' && echo "$m3" | grep -qv 'shards=12/12'; then log "ALERT mini3 Gemma eval not alive"; fi

  sleep "$POLL_S"
done
