#!/usr/bin/env bash
# After full-param SFT: push mathy-sft + run artifacts to Hub, then start LoRA Optuna.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Optional personal convenience (not in-repo): ~/.local/bin/posttrain-notify
_notify() {
  if command -v posttrain-notify >/dev/null 2>&1; then
    posttrain-notify "$@" || true
  elif [[ -x "${HOME}/.local/bin/posttrain-notify" ]]; then
    "${HOME}/.local/bin/posttrain-notify" "$@" || true
  fi
}

SFT_OUT="${SFT_OUT:-outputs/sft-gsm8k-full}"
HUB_MODEL="${HUB_MODEL:-YuvrajSingh9886/mathy-sft}"
HUB_DATA="${HUB_DATA:-YuvrajSingh9886/Mathy}"
LORA_CONFIG="${LORA_CONFIG:-configs/sft_optuna.yaml}"
LORA_SWEEP_FLAGS="${LORA_SWEEP_FLAGS:---lora --study-tag lora}"

mkdir -p outputs/optuna "$SFT_OUT"
# Single-flight vs train_sft AFTER_SFT + watch_after_sft
exec 9>"${SFT_OUT}/.after_sft.lock"
if ! flock -n 9; then
  echo "after_sft: another handoff holds the lock — exiting"
  exit 0
fi
if [[ -f "${SFT_OUT}/.after_sft_done" ]]; then
  echo "after_sft: already completed — exiting"
  exit 0
fi
date -u +'%Y-%m-%dT%H:%M:%SZ' >"${SFT_OUT}/.after_sft_started"
_notify 'SFT done' 'Uploading mathy-sft + artifacts, then LoRA Optuna…'

uv run python - <<PY
from pathlib import Path
from huggingface_hub import HfApi, create_repo

api = HfApi()
out = Path("${SFT_OUT}")
model_repo = "${HUB_MODEL}"
data_repo = "${HUB_DATA}"

create_repo(model_repo, repo_type="model", exist_ok=True, private=False)
# Hub model = final/ only (best checkpoint). Skip mid-run ckpts (~GB each) + logs.
final = out / "final"
assert final.is_dir(), f"missing {final}"
card = """---
license: apache-2.0
base_model: HuggingFaceTB/SmolLM2-360M-Instruct
tags: [mathy, gsm8k, sft, smollm2]
---

# Mathy SFT

Full-parameter SFT of SmolLM2-360M-Instruct on GSM8K with \`<reasoning>\` / \`<answer>\` tags
(Mac Mini M4 · MPS · bf16 · packing).

Artifacts: [\`YuvrajSingh9886/Mathy\`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy).
"""
(final / "README.md").write_text(card)
api.upload_folder(
    folder_path=str(final),
    repo_id=model_repo,
    repo_type="model",
    commit_message="mathy-sft full-param GSM8K (best checkpoint)",
)
print(f"model → https://huggingface.co/{model_repo}")

create_repo(data_repo, repo_type="dataset", exist_ok=True, private=False)
for name in ("metrics.jsonl", "train.log", "run_snapshot.json", "README.md"):
    p = out / name
    if p.exists():
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=f"sft/full-k0/{name}",
            repo_id=data_repo,
            repo_type="dataset",
            commit_message=f"sft/full-k0/{name}",
        )
print(f"artifacts → https://huggingface.co/datasets/{data_repo}/tree/main/sft/full-k0")
PY

tmux kill-session -t sft-lora-optuna 2>/dev/null || true
tmux new-session -d -s sft-lora-optuna "cd '${ROOT}' && \
  mkdir -p outputs/optuna && \
  (CONFIG='${LORA_CONFIG}' ./run.sh sweep ${LORA_SWEEP_FLAGS} 2>&1 | tee outputs/optuna/sft-lora-k0-console.log); \
  EC=\${PIPESTATUS[0]}; \
  if [ \$EC -eq 0 ]; then \
    if command -v posttrain-notify >/dev/null 2>&1; then posttrain-notify 'LoRA Optuna done' 'Uploading…'; \
    elif [ -x \"\$HOME/.local/bin/posttrain-notify\" ]; then \"\$HOME/.local/bin/posttrain-notify\" 'LoRA Optuna done' 'Uploading…'; fi; \
    bash scripts/hub.sh lora-optuna; \
    if command -v posttrain-notify >/dev/null 2>&1; then posttrain-notify 'LoRA Optuna uploaded' 'Hub ready'; \
    elif [ -x \"\$HOME/.local/bin/posttrain-notify\" ]; then \"\$HOME/.local/bin/posttrain-notify\" 'LoRA Optuna uploaded' 'Hub ready'; fi; \
  else \
    if command -v posttrain-notify >/dev/null 2>&1; then posttrain-notify 'LoRA Optuna failed' \"exit \$EC\"; \
    elif [ -x \"\$HOME/.local/bin/posttrain-notify\" ]; then \"\$HOME/.local/bin/posttrain-notify\" 'LoRA Optuna failed' \"exit \$EC\"; fi; \
  fi; \
  exit \$EC"

_notify 'LoRA Optuna started' "tmux sft-lora-optuna · ${LORA_CONFIG} (lr, r, alpha · 8 trials)"
date -u +'%Y-%m-%dT%H:%M:%SZ' >"${SFT_OUT}/.after_sft_done"
echo "launched tmux sft-lora-optuna"
tmux ls
