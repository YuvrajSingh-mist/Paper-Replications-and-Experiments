#!/usr/bin/env bash
# Lay out Mathy dataset folders for the four post-train stages + stage Trackio dumps.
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
    "sft/full": (
        "Full-parameter SFT (Mathy)",
        "SmolLM2-360M-Instruct · full FT on GSM8K.\n"
        "Round-1 @512 (k=0 demos) → model mathy-sft.\n"
        "Next: k-shot FT with demos in train prompts (fewshot_seed=7, max_length=2048).\n"
        "Model: https://huggingface.co/YuvrajSingh9886/mathy-sft\n"
        "See also: data_explore/ for length probes; WORKLOG.md in git for decisions.",
    ),
    "sft/lora": (
        "LoRA SFT (Mathy)",
        "SmolLM2-360M-Instruct · LoRA on full GSM8K train · Optuna best lr/r/α.\n"
        "Round-1 @512 (k=0 demos). Model: YuvrajSingh9886/mathy-sft-lora (upload after eval).\n"
        "See trackio/mathy-sft-lora-optuna for HPO curves.",
    ),
    "grpo/full": (
        "GRPO full-parameter (Mathy) — planned",
        "Not run yet. Placeholder for full-FT GRPO after SFT.\n"
        "Model id (planned): YuvrajSingh9886/mathy-grpo",
    ),
    "grpo/lora": (
        "GRPO LoRA (Mathy) — planned",
        "Not run yet. Placeholder for LoRA GRPO (+ optional vllm-metal workers).\n"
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
        commit_message=f"{path}: stage README",
    )
    print(f"→ {path}/README.md")

# Point trackio exports at stage names (copy note into trackio/)
note = staging / "trackio_README.md"
note.write_text(
    """# Trackio by stage

| Folder | Stage |
| --- | --- |
| `trackio/mathy-sft/` | **sft/full** Trackio DB + PNG charts |
| `trackio/mathy-sft-lora/` | **sft/lora** (filled after full LoRA retrain) |
| `trackio/mathy-sft-lora-optuna/` | LoRA Optuna HPO curves (subset fidelity) |
| `trackio/mathy-grpo/` | **grpo/full** (pending) |
| `trackio/mathy-grpo-lora/` | **grpo/lora** (pending) |

Re-export: `./scripts/hub.sh trackio`
"""
)
api.upload_file(
    path_or_fileobj=str(note),
    path_in_repo="trackio/README.md",
    repo_id=repo,
    repo_type="dataset",
    commit_message="trackio: map folders to sft/grpo stages",
)
print(f"https://huggingface.co/datasets/{repo}/tree/main")
PY
