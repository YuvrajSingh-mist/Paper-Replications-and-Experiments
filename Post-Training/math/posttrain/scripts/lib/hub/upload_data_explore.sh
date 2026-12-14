#!/usr/bin/env bash
# Upload local length / data-explore artifacts → Mathy/data_explore/ on Hub.
# Also refreshes a short README that points at WORKLOG as narrative SoT.
#
#   ./scripts/hub.sh data-explore
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

export HUB_DATA="${HUB_DATA:-YuvrajSingh9886/Mathy}"
export SRC="${SRC:-outputs/data_explore}"
export PREFIX="${PREFIX:-data_explore}"

mkdir -p "$SRC"
cat >"${SRC}/README.md" <<'EOF'
# data_explore (Mathy)

Token-length probes for SmolLM2-360M-Instruct GSM8K SFT chats.

| File | What |
| --- | --- |
| `gsm8k_token_lengths.json` / `.md` | Round-1 k=0 train chat lengths |
| `gsm8k_token_hist_train.png` | Train full-chat histogram |
| `gsm8k_k5_prompt_lengths.json` | Eval-style k=5 prompt lengths (older probe) |
| `gsm8k_k3_k5_prompt_lengths.json` | Eval-style k=3/k=5 prompt lengths |
| `gsm8k_kshot_train_prompt_lengths_seed7.json` / `.md` | **FT train** chats with k demos in prompt (`fewshot_seed=7`) |

**Narrative / locked decisions live in repo `WORKLOG.md`** (max_length=2048 for k-shot FT, packing off).
EOF

uv run python - <<PY
from pathlib import Path
from huggingface_hub import HfApi, create_repo
import os

api = HfApi()
repo = os.environ.get("HUB_DATA", "YuvrajSingh9886/Mathy")
src = Path("${SRC}")
prefix = "${PREFIX}"
create_repo(repo, repo_type="dataset", exist_ok=True, private=False)

files = sorted(p for p in src.iterdir() if p.is_file() and not p.name.startswith("."))
if not files:
    raise SystemExit(f"no files under {src}")

# One folder upload keeps Hub tree tidy.
api.upload_folder(
    folder_path=str(src),
    path_in_repo=prefix,
    repo_id=repo,
    repo_type="dataset",
    commit_message=f"{prefix}: sync length probes + README",
    allow_patterns=["*.json", "*.md", "*.png"],
)
print(f"uploaded {len(files)} files → https://huggingface.co/datasets/{repo}/tree/main/{prefix}")
for p in files:
    print(" ", p.name)
PY
