#!/usr/bin/env bash
# After full-data LoRA SFT: push adapter to mathy-sft-lora + artifacts under Mathy/sft/lora/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

SFT_OUT="${SFT_OUT:-outputs/sft-lora-gsm8k-full}"
HUB_MODEL="${HUB_MODEL:-YuvrajSingh9886/mathy-sft-lora}"
HUB_DATA="${HUB_DATA:-YuvrajSingh9886/Mathy}"

_notify() {
  if command -v posttrain-notify >/dev/null 2>&1; then
    posttrain-notify "$@" || true
  elif [[ -x "${HOME}/.local/bin/posttrain-notify" ]]; then
    "${HOME}/.local/bin/posttrain-notify" "$@" || true
  fi
}

_notify 'LoRA SFT' 'Uploading adapter + Mathy/sft/lora artifacts…'

uv run python - <<PY
from pathlib import Path
from huggingface_hub import HfApi, create_repo

api = HfApi()
out = Path("${SFT_OUT}")
final = out / "final"
assert final.is_dir(), f"missing {final}"
model_repo = "${HUB_MODEL}"
data_repo = "${HUB_DATA}"

create_repo(model_repo, repo_type="model", exist_ok=True, private=False)
card = """---
license: apache-2.0
base_model: HuggingFaceTB/SmolLM2-360M-Instruct
tags: [mathy, gsm8k, sft, lora, smollm2, peft]
library_name: peft
---

# Mathy SFT (LoRA)

LoRA SFT of SmolLM2-360M-Instruct on full GSM8K train
(Optuna best: lr≈2.61e-4, r=16, α=128 · Mac Mini M4 · MPS · bf16).

Artifacts: [\`YuvrajSingh9886/Mathy\`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main/sft/lora).
"""
(final / "README.md").write_text(card)
api.upload_folder(
    folder_path=str(final),
    repo_id=model_repo,
    repo_type="model",
    commit_message="mathy-sft-lora full GSM8K (Optuna best lr/r/alpha)",
)
print(f"model → https://huggingface.co/{model_repo}")

create_repo(data_repo, repo_type="dataset", exist_ok=True, private=False)
for name in ("metrics.jsonl", "train.log", "run_snapshot.json", "README.md"):
    p = out / name
    if p.exists():
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=f"sft/lora/{name}",
            repo_id=data_repo,
            repo_type="dataset",
            commit_message=f"sft/lora/{name}",
        )
# also copy final README into dataset tree
api.upload_file(
    path_or_fileobj=str(final / "README.md"),
    path_in_repo="sft/lora/README.md",
    repo_id=data_repo,
    repo_type="dataset",
    commit_message="sft/lora/README.md",
)
print(f"artifacts → https://huggingface.co/datasets/{data_repo}/tree/main/sft/lora")
PY

# Refresh Trackio export for LoRA project if DB exists
if [[ -f "${HOME}/.cache/huggingface/trackio/mathy-sft-lora.db" ]]; then
  PROJECTS='mathy-sft-lora' OUT_ROOT=outputs/trackio-export-lora bash scripts/hub.sh trackio || true
fi

_notify 'LoRA SFT uploaded' 'Hub mathy-sft-lora + Mathy/sft/lora ready'
echo "done"
