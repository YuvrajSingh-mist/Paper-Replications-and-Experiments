#!/usr/bin/env bash
# Push LoRA Optuna Round-1 artifacts into Mathy/optuna/sft-lora-hpo/
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
uv run python - <<'PY'
from pathlib import Path
from huggingface_hub import HfApi, create_repo

api = HfApi()
repo = "YuvrajSingh9886/Mathy"
create_repo(repo, repo_type="dataset", exist_ok=True)
root = Path("outputs/optuna")
folder = root / "sft-lora-hpo"
if not folder.is_dir():
    raise SystemExit(f"missing {folder}")
api.upload_folder(
    folder_path=str(folder),
    path_in_repo="optuna/sft-lora-hpo",
    repo_id=repo,
    repo_type="dataset",
    commit_message="LoRA Optuna Round-1 (lr, r, alpha)",
)
db = root / "sft-lora-hpo.db"
if db.exists():
    api.upload_file(
        path_or_fileobj=str(db),
        path_in_repo="optuna/sft-lora-hpo.db",
        repo_id=repo,
        repo_type="dataset",
        commit_message="optuna/sft-lora-hpo.db",
    )
print(f"https://huggingface.co/datasets/{repo}/tree/main/optuna/sft-lora-hpo")
PY
