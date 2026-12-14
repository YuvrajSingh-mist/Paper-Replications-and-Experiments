#!/usr/bin/env bash
# Lay out Mathy dataset folders — always explicit -k{K} (including k0).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

export HUB_DATA="${HUB_DATA:-YuvrajSingh9886/Mathy}"

uv run python - <<'PY'
from pathlib import Path
from huggingface_hub import HfApi, create_repo

api = HfApi()
repo = __import__("os").environ["HUB_DATA"]
create_repo(repo, repo_type="dataset", exist_ok=True, private=False)

stages = {
    "sft/full-k0": (
        "Full-parameter SFT · train-k=0",
        "Round-1 @512. Model: YuvrajSingh9886/mathy-sft (k=0 alias).\n"
        "Sibling arms: `sft/full-k{K}/` → models `mathy-sft-k{K}`.\n",
    ),
    "sft/full-k3": (
        "Full-parameter SFT · train-k=3",
        "Model: YuvrajSingh9886/mathy-sft-k3 · eval @ k=3 × 3 seeds.\n",
    ),
    "sft/lora-k0": (
        "LoRA SFT · train-k=0",
        "Round-1 @512. Model: YuvrajSingh9886/mathy-sft-lora (k=0 alias).\n"
        "Sibling arms: `sft/lora-k{K}/` → models `mathy-sft-lora-k{K}`.\n"
        "HPO for this arm: `optuna/sft-lora-k0/` + `trackio/mathy-sft-lora-optuna/`.\n",
    ),
    "sft/lora-k3": (
        "LoRA SFT · train-k=3 (placeholder until upload)",
        "Model (planned): YuvrajSingh9886/mathy-sft-lora-k3.\n"
        "Filled by `KIND=lora K=3 bash scripts/lib/hub/upload_arm.sh` after eval.\n"
        "HPO: `optuna/sft-lora-k3/`.\n",
    ),
    "optuna/sft-full-k0": (
        "Full-FT Optuna · train-k=0",
        "LR search (2k subset) that drove `sft/full-k0/` + model `mathy-sft`.\n"
        "**Not** the full-data FT — that lives under `sft/full-k0/`.\n",
    ),
    "optuna/sft-full-k1": (
        "Full-FT Optuna · train-k=1",
        "LR search that drives `sft/full-k1/` + model `mathy-sft-k1` (upload after train/eval).\n",
    ),
    "optuna/sft-full-k3": (
        "Full-FT Optuna · train-k=3",
        "LR search that drove `sft/full-k3/` + model `mathy-sft-k3`.\n",
    ),
    "optuna/sft-lora-k0": (
        "LoRA Optuna · train-k=0",
        "HPO (lr / r / α, 2k subset) for **LoRA SFT k=0**. Best trial → `sft/lora-k0/` + `mathy-sft-lora`.\n"
        "Not the full-data LoRA train — see `sft/lora-k0/`.\n",
    ),
    "grpo/full-k0": (
        "GRPO full-parameter · train-k=0 — planned",
        "Model id (planned): YuvrajSingh9886/mathy-grpo",
    ),
    "grpo/lora-k0": (
        "GRPO LoRA · train-k=0 — planned",
        "Model id (planned): YuvrajSingh9886/mathy-grpo-lora",
    ),
}

staging = Path("outputs/_mathy_stage_readme")
staging.mkdir(parents=True, exist_ok=True)
for path, (title, body) in stages.items():
    text = f"# {title}\n\n{body}\n"
    local = staging / path.replace("/", "__")
    local.write_text(text)
    api.upload_file(
        path_or_fileobj=str(local),
        path_in_repo=f"{path}/README.md",
        repo_id=repo,
        repo_type="dataset",
        commit_message=f"{path}: stage README (explicit k0)",
    )
    print(f"→ {path}/README.md")

note = staging / "trackio_README.md"
note.write_text(
    """# Trackio by stage

| Folder | Stage |
| --- | --- |
| `trackio/mathy-sft/` | **sft/full-k0** (+ k1/k3 runs in same project) |
| `trackio/mathy-sft-lora/` | **sft/lora-k0** finals |
| `trackio/mathy-sft-lora-optuna/` | LoRA Optuna **k=0** (`optuna/sft-lora-k0`) |
| `trackio/mathy-sft-optuna/` | full-FT Optuna + LoRA Optuna k≥1 trials |
| `trackio/mathy-grpo/` | **grpo/full-k0** (pending) |
| `trackio/mathy-grpo-lora/` | **grpo/lora-k0** (pending) |

Re-export: `./scripts/hub.sh trackio`
"""
)
api.upload_file(
    path_or_fileobj=str(note),
    path_in_repo="trackio/README.md",
    repo_id=repo,
    repo_type="dataset",
    commit_message="trackio: map folders to explicit -k0 stages",
)
print(f"https://huggingface.co/datasets/{repo}/tree/main/sft")
PY
