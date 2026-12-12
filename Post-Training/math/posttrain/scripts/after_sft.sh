#!/usr/bin/env bash
# After full-param SFT: push mathy-sft + run artifacts to Hub, then start LoRA Optuna.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

NOTIFY="${ROOT}/scripts/logging/notify.sh"
SFT_OUT="${SFT_OUT:-outputs/sft-gsm8k-full}"
HUB_MODEL="${HUB_MODEL:-YuvrajSingh9886/mathy-sft}"
HUB_DATA="${HUB_DATA:-YuvrajSingh9886/Mathy}"
LORA_CONFIG="${LORA_CONFIG:-configs/sft_lora_optuna.yaml}"

mkdir -p outputs/optuna
bash "$NOTIFY" 'SFT done' 'Uploading mathy-sft + artifacts, then LoRA Optuna…'

uv run python - <<PY
from pathlib import Path
from huggingface_hub import HfApi, create_repo

api = HfApi()
out = Path("${SFT_OUT}")
model_repo = "${HUB_MODEL}"
data_repo = "${HUB_DATA}"

create_repo(model_repo, repo_type="model", exist_ok=True, private=False)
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
(out / "README.md").write_text(card)
ignore = [
    "checkpoint-*/optimizer.pt",
    "checkpoint-*/scheduler.pt",
    "checkpoint-*/rng_state.pth",
    "checkpoint-*/trainer_state.json",
    "_*/**",
    "train_console.log",
    "monitor.log",
]
api.upload_folder(
    folder_path=str(out),
    repo_id=model_repo,
    repo_type="model",
    commit_message="mathy-sft full-param GSM8K checkpoint",
    ignore_patterns=ignore,
)
print(f"model → https://huggingface.co/{model_repo}")

create_repo(data_repo, repo_type="dataset", exist_ok=True, private=False)
for name in ("metrics.jsonl", "train.log", "run_snapshot.json", "README.md"):
    p = out / name
    if p.exists():
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=f"sft/full/{name}",
            repo_id=data_repo,
            repo_type="dataset",
            commit_message=f"sft/full/{name}",
        )
print(f"artifacts → https://huggingface.co/datasets/{data_repo}/tree/main/sft/full")
PY

tmux kill-session -t sft-lora-optuna 2>/dev/null || true
tmux new-session -d -s sft-lora-optuna "cd '${ROOT}' && \
  mkdir -p outputs/optuna && \
  (CONFIG='${LORA_CONFIG}' ./run.sh sweep 2>&1 | tee outputs/optuna/sft-lora-hpo-console.log); \
  EC=\${PIPESTATUS[0]}; \
  if [ \$EC -eq 0 ]; then \
    bash scripts/logging/notify.sh 'LoRA Optuna done' 'Uploading to Mathy/optuna/sft-lora-hpo…'; \
    bash scripts/upload_lora_optuna.sh && \
    bash scripts/logging/notify.sh 'LoRA Optuna uploaded' 'Hub Mathy/optuna/sft-lora-hpo ready'; \
  else \
    bash scripts/logging/notify.sh 'LoRA Optuna failed' \"exit \$EC — see sft-lora-hpo-console.log\"; \
  fi; \
  exit \$EC"

bash "$NOTIFY" 'LoRA Optuna started' "tmux sft-lora-optuna · ${LORA_CONFIG} (lr, r, alpha · 8 trials)"
echo "launched tmux sft-lora-optuna"
tmux ls
