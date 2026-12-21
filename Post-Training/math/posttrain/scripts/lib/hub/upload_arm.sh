#!/usr/bin/env bash
# Final Hub upload for one FT/LoRA arm (always run at end of chain unless wiped).
#
#   KIND=full K=3 EVAL_K=3 bash scripts/lib/hub/upload_arm.sh
#   KIND=lora K=0 EVAL_K=0 bash scripts/lib/hub/upload_arm.sh
#
# Uploads: Trainer final/ → model repo; logs + recipe + optuna + lm_eval + Trackio → Mathy dataset.
# Mid-run checkpoint-* stay local (not uploaded).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"

KIND="${KIND:?set KIND=full|lora}"
K="${K:-0}"
EVAL_K="${EVAL_K:-$K}"
FEWSHOT_SEED="${FEWSHOT_SEED:-7}"
HUB_DATA="${HUB_DATA:-YuvrajSingh9886/Mathy}"
COLL="${COLL:-YuvrajSingh9886/mathy-6b1ffb436ee1c7bb16e4cfb1}"
FLAG_DIR="${FLAG_DIR:-outputs/handoff}"

# Dataset paths include explicit model family + -k{K} (e.g. sft/smollm2-full-k0, sft/gemma-lora-k0).
MODEL_FAMILY="${MODEL_FAMILY:-}"
if [[ -z "$MODEL_FAMILY" ]]; then
  if [[ "${BASE_MODEL:-}${HUB_MODEL:-}${SFT_OUT:-}" == *gemma* ]]; then
    MODEL_FAMILY="gemma"
  else
    MODEL_FAMILY="smollm2"
  fi
fi

if [[ "$KIND" == "full" ]]; then
  DATA_PREFIX="${DATA_PREFIX:-sft/${MODEL_FAMILY}-full-k${K}}"
  HUB_OPTUNA_PREFIX="${HUB_OPTUNA_PREFIX:-optuna/${MODEL_FAMILY}-sft-full-k${K}}"
  if [[ "$K" == "0" ]]; then
    SFT_OUT="${SFT_OUT:-outputs/sft-gsm8k-full}"
    HUB_MODEL="${HUB_MODEL:-YuvrajSingh9886/mathy-${MODEL_FAMILY}-sft-k0}"
    EVAL_OUT="${EVAL_OUT:-outputs/lm_eval/mathy-sft-full-gsm8k-k0-5-3seeds}"
    TRACKIO_PROJECTS="${TRACKIO_PROJECTS:-mathy-sft}"
    OPTUNA_DIR="${OPTUNA_DIR:-outputs/optuna/sft-full-k0}"
  else
    SFT_OUT="${SFT_OUT:-outputs/sft-gsm8k-full-k${K}}"
    HUB_MODEL="${HUB_MODEL:-YuvrajSingh9886/mathy-${MODEL_FAMILY}-sft-k${K}}"
    EVAL_OUT="${EVAL_OUT:-outputs/lm_eval/mathy-sft-full-k${K}-gsm8k-k${EVAL_K}-3seeds}"
    TRACKIO_PROJECTS="${TRACKIO_PROJECTS:-mathy-sft mathy-sft-optuna}"
    OPTUNA_DIR="${OPTUNA_DIR:-outputs/optuna/sft-full-k${K}}"
  fi
  SUMMARY_JSON="${SUMMARY_JSON:-${FLAG_DIR}/ft_k${K}_eval_k${EVAL_K}_summary.json}"
  RECIPE_JSON="${RECIPE_JSON:-${FLAG_DIR}/ft_k${K}_sft_recipe.json}"
  BEST_JSON="${BEST_JSON:-${FLAG_DIR}/ft_k${K}_optuna_best.json}"
  DONE_FLAG="${DONE_FLAG:-${FLAG_DIR}/ft_k${K}_hub_upload_done}"
elif [[ "$KIND" == "lora" ]]; then
  DATA_PREFIX="${DATA_PREFIX:-sft/${MODEL_FAMILY}-lora-k${K}}"
  HUB_OPTUNA_PREFIX="${HUB_OPTUNA_PREFIX:-optuna/${MODEL_FAMILY}-sft-lora-k${K}}"
  if [[ "$K" == "0" ]]; then
    SFT_OUT="${SFT_OUT:-outputs/sft-lora-gsm8k-full}"
    HUB_MODEL="${HUB_MODEL:-YuvrajSingh9886/mathy-${MODEL_FAMILY}-sft-lora-k0}"
    EVAL_OUT="${EVAL_OUT:-outputs/lm_eval/mathy-sft-lora-gsm8k-k0-3seeds}"
    # also accept legacy local name
    [[ -d "$EVAL_OUT" ]] || EVAL_OUT="outputs/lm_eval/mathy-sft-lora-gsm8k-k0-5-3seeds"
    TRACKIO_PROJECTS="${TRACKIO_PROJECTS:-mathy-sft-lora mathy-sft-lora-optuna}"
    OPTUNA_DIR="${OPTUNA_DIR:-outputs/optuna/sft-lora-k0}"
  else
    SFT_OUT="${SFT_OUT:-outputs/sft-lora-gsm8k-full-k${K}}"
    HUB_MODEL="${HUB_MODEL:-YuvrajSingh9886/mathy-${MODEL_FAMILY}-sft-lora-k${K}}"
    EVAL_OUT="${EVAL_OUT:-outputs/lm_eval/mathy-sft-lora-k${K}-gsm8k-k${EVAL_K}-3seeds}"
    TRACKIO_PROJECTS="${TRACKIO_PROJECTS:-mathy-sft-lora mathy-sft-optuna mathy-sft-lora-optuna}"
    OPTUNA_DIR="${OPTUNA_DIR:-outputs/optuna/sft-lora-k${K}}"
  fi
  SUMMARY_JSON="${SUMMARY_JSON:-${FLAG_DIR}/lora_k${K}_eval_k${EVAL_K}_summary.json}"
  RECIPE_JSON="${RECIPE_JSON:-${FLAG_DIR}/lora_k${K}_sft_recipe.json}"
  BEST_JSON="${BEST_JSON:-${FLAG_DIR}/lora_k${K}_optuna_best.json}"
  DONE_FLAG="${DONE_FLAG:-${FLAG_DIR}/lora_k${K}_hub_upload_done}"
else
  echo "KIND must be full|lora" >&2
  exit 2
fi

ts(){ date '+%Y-%m-%dT%H:%M:%S%z'; }
mkdir -p "$FLAG_DIR" "$SFT_OUT"

if [[ -f "$DONE_FLAG" && "${FORCE_HUB_UPLOAD:-0}" != "1" ]]; then
  echo "[$(ts)] already uploaded ($DONE_FLAG) — set FORCE_HUB_UPLOAD=1 to redo"
  exit 0
fi

FINAL="${SFT_OUT}/final"
if [[ ! -f "${FINAL}/config.json" && ! -f "${FINAL}/adapter_config.json" ]]; then
  echo "[$(ts)] missing ${FINAL} — abort upload" >&2
  exit 1
fi

echo "[$(ts)] Hub upload KIND=${KIND} K=${K} EVAL_K=${EVAL_K}"
echo "  model=${HUB_MODEL}"
echo "  data=${HUB_DATA}/${DATA_PREFIX}"
echo "  eval=${EVAL_OUT}"
echo "  optuna_local=${OPTUNA_DIR} → hub ${HUB_OPTUNA_PREFIX}"

export KIND K EVAL_K HUB_MODEL HUB_DATA DATA_PREFIX SFT_OUT EVAL_OUT \
  SUMMARY_JSON RECIPE_JSON BEST_JSON OPTUNA_DIR HUB_OPTUNA_PREFIX COLL FINAL

uv run python - <<'PY'
from pathlib import Path
import json
import os
from huggingface_hub import HfApi, create_repo

api = HfApi()
kind = os.environ["KIND"]
k = os.environ["K"]
eval_k = os.environ["EVAL_K"]
model_repo = os.environ["HUB_MODEL"]
data_repo = os.environ["HUB_DATA"]
prefix = os.environ["DATA_PREFIX"]
out = Path(os.environ["SFT_OUT"])
final = Path(os.environ["FINAL"])
coll = os.environ["COLL"]

base_model = os.environ.get("BASE_MODEL", "")
if not base_model:
    ac = final / "adapter_config.json"
    if ac.exists():
        raw_base = str((json.loads(ac.read_text())).get("base_model_name_or_path") or "")
        if "gemma-3-270m-it" in raw_base.lower():
            base_model = "google/gemma-3-270m-it"
        elif raw_base and not raw_base.startswith("/"):
            base_model = raw_base
if not base_model:
    base_model = "google/gemma-3-270m-it" if "gemma" in model_repo.lower() else "HuggingFaceTB/SmolLM2-360M-Instruct"
model_tag = "gemma-3-270m-it" if "gemma" in base_model.lower() else "smollm2"

create_repo(model_repo, repo_type="model", exist_ok=True, private=False)
tag_k = f"k{k}" if k != "0" else "k0"
kind_tag = "lora" if kind == "lora" else "full-ft"
kind_label = "LoRA" if kind == "lora" else "Full-FT"
family_label = "Gemma-3-270m-it" if "gemma" in base_model.lower() else "SmolLM2-360M-Instruct"
short_name = model_repo.split("/", 1)[-1]
eval_sum = {}
es_p = Path(os.environ.get("SUMMARY_JSON", ""))
if es_p.is_file():
    try:
        eval_sum = json.loads(es_p.read_text())
    except Exception:
        eval_sum = {}
final_m = {}
fm_p = out / "final_metrics.json"
if fm_p.is_file():
    try:
        final_m = json.loads(fm_p.read_text())
    except Exception:
        final_m = {}
strict_s = (
    f"{eval_sum['strict_mean']:.4f}±{eval_sum.get('strict_std', 0.0):.4f}"
    if "strict_mean" in eval_sum
    else "—"
)
flex_s = (
    f"{eval_sum['flex_mean']:.4f}±{eval_sum.get('flex_std', 0.0):.4f}"
    if "flex_mean" in eval_sum
    else "—"
)
eval_loss_s = f"{final_m['eval_loss']:.4f}" if isinstance(final_m.get("eval_loss"), (int, float)) else "—"
lora_line = ""
ac_p = final / "adapter_config.json"
if ac_p.is_file():
    ac_d = json.loads(ac_p.read_text())
    lora_line = (
        f"| LoRA | `r={ac_d.get('r')}, α={ac_d.get('lora_alpha')}, "
        f"dropout={ac_d.get('lora_dropout')}` |\n"
    )
card = f"""---
license: apache-2.0
base_model: {base_model}
datasets:
- openai/gsm8k
language:
- en
tags:
- mathy
- gsm8k
- sft
- {model_tag}
- {kind_tag}
- {tag_k}
---

# {short_name}

Part of the [**Mathy**](https://huggingface.co/collections/{coll}) project — post-training small instruct models on [GSM8K](https://huggingface.co/datasets/openai/gsm8k) with structured `<reasoning>` / `<answer>` tags on Apple Silicon (MPS).

**Arm:** {family_label} · **{kind_label}** · `train-k={k}` / `eval-k={eval_k}` (Trainer `final/` only — no mid-run checkpoints).

## GSM8K Test Scores (`n=1319`, greedy, 3 seeds `{{7, 42, 1234}}`)

| strict (`<answer>`) | flex (any number) | `eval_loss` |
| :---: | :---: | :---: |
| **{strict_s}** | {flex_s} | {eval_loss_s} |

## Configuration

| Setting | Value |
| --- | --- |
| Base model | [`{base_model}`](https://huggingface.co/{base_model}) |
| Method | {kind_label} (TRL `SFTTrainer`, MPS `bf16`) |
| Few-shot demos (`train-k` / `eval-k`) | `{k}` / `{eval_k}` |
{lora_line}
## Artifacts & Links

- **Dataset / logs / evals:** [`{data_repo}/{prefix}`](https://huggingface.co/datasets/{data_repo}/tree/main/{prefix})
- **HF Collection:** [Mathy](https://huggingface.co/collections/{coll})
- **Code & WORKLOG:** [GitHub (`smollm-gsm8k`)](https://github.com/YuvrajSingh-mist/Paper-Replications-and-Experiments/tree/smollm-gsm8k/Post-Training/math/posttrain)
"""
(final / "README.md").write_text(card)
api.upload_folder(
    folder_path=str(final),
    repo_id=model_repo,
    repo_type="model",
    commit_message=f"{model_repo} final/ (train-k={k})",
    # Replace prior files on Hub cleanly while keeping mid-run/optimizer state out.
    delete_patterns=["*"],
    ignore_patterns=["*.pt", "rng_state*", "trainer_state.json", "scheduler.pt"],
)
print(f"model → https://huggingface.co/{model_repo}")

create_repo(data_repo, repo_type="dataset", exist_ok=True, private=False)
(out / "_hub_readme.md").write_text(
    f"# {prefix}\n\nmodel `{model_repo}` · train-k={k} · eval-k={eval_k}\n"
)
api.upload_file(
    path_or_fileobj=str(out / "_hub_readme.md"),
    path_in_repo=f"{prefix}/README.md",
    repo_id=data_repo,
    repo_type="dataset",
    commit_message=f"{prefix}/README",
)

for name in (
    "metrics.jsonl",
    "train.log",
    "train_console.log",
    "run_snapshot.json",
    "final_metrics.json",
):
    p = out / name
    if p.exists():
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=f"{prefix}/{name}",
            repo_id=data_repo,
            repo_type="dataset",
            commit_message=f"{prefix}/{name}",
        )

for src, dst in [
    (os.environ["RECIPE_JSON"], f"{prefix}/sft_recipe.json"),
    (os.environ["BEST_JSON"], f"{prefix}/optuna_best.json"),
    (os.environ["SUMMARY_JSON"], f"{prefix}/eval_summary.json"),
]:
    p = Path(src)
    if p.exists():
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=dst,
            repo_id=data_repo,
            repo_type="dataset",
            commit_message=dst,
        )

opt = Path(os.environ["OPTUNA_DIR"])
hub_opt = os.environ.get("HUB_OPTUNA_PREFIX") or f"optuna/sft-{kind}-k{k}"
if opt.is_dir():
    api.upload_folder(
        folder_path=str(opt),
        path_in_repo=hub_opt,
        repo_id=data_repo,
        repo_type="dataset",
        commit_message=hub_opt,
        ignore_patterns=["**/checkpoint-*", "**/*.pt", "**/*.safetensors", "**/runs/**"],
    )

try:
    api.add_collection_item(coll, model_repo, "model", exists_ok=True)
except Exception as e:
    print("collection:", e)
print(f"artifacts → https://huggingface.co/datasets/{data_repo}/tree/main/{prefix}")
PY

# lm_eval shards (direct upload via huggingface_hub)
if [[ -d "$EVAL_OUT" ]]; then
  echo "[$(ts)] uploading lm_eval shards under ${EVAL_OUT}"
  uv run python -c "
from pathlib import Path
from huggingface_hub import HfApi
api = HfApi()
root = Path('${EVAL_OUT}')
for shard in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith('gsm8k-')):
    dst = f'lm_eval/runs/{root.name}/{shard.name}'
    api.upload_folder(folder_path=str(shard), path_in_repo=dst, repo_id='${HUB_DATA}', repo_type='dataset', commit_message=dst)
    print(f'uploaded {dst}')
" || true
fi

# Trackio export (from local cache — already merged from mini2 on mini1)
echo "[$(ts)] uploading Trackio projects: ${TRACKIO_PROJECTS}"
PROJECTS="${TRACKIO_PROJECTS}" OUT_ROOT="outputs/trackio-export-${KIND}-k${K}" \
  bash scripts/hub.sh trackio || true

date -u +'%Y-%m-%dT%H:%M:%SZ' >"$DONE_FLAG"
echo "[$(ts)] Hub upload DONE → ${DONE_FLAG}"
