#!/usr/bin/env bash
# Push LoRA Optuna k=0 → Mathy/optuna/sft-lora-k0/
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
KIND=lora K=0 bash scripts/lib/hub/upload_arm.sh 2>/dev/null || true
# Always push the Optuna study folder + db even if final/ missing
uv run python - <<'PY'
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi()
repo = "YuvrajSingh9886/Mathy"
root = Path("outputs/optuna")
folder = root / "sft-lora-k0"
assert folder.is_dir(), folder
api.upload_folder(
    folder_path=str(folder),
    path_in_repo="optuna/sft-lora-k0",
    repo_id=repo,
    repo_type="dataset",
    commit_message="optuna/sft-lora-k0 (trials)",
    ignore_patterns=["**/checkpoint-*", "**/*.pt", "**/*.safetensors"],
)
for name in ("sft-lora-k0.db", "sft-lora-k0-console.log"):
    p = root / name
    if p.is_file():
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=f"optuna/{name}",
            repo_id=repo,
            repo_type="dataset",
            commit_message=f"optuna/{name}",
        )
print(f"https://huggingface.co/datasets/{repo}/tree/main/optuna/sft-lora-k0")
PY
