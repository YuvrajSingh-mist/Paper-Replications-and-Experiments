#!/usr/bin/env bash
# Delete Hub paths left over from the wiped wrong-recipe FT (k demos NOT in train).
# Keeps: baselines (SmolLM2 k-sweep), Round-1 @512 Optuna/Trackio/mathy-sft, base+FT k=0 evals.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DATASET="${DATASET:-YuvrajSingh9886/Mathy}"

uv run python - <<'PY'
from __future__ import annotations
from huggingface_hub import HfApi, list_repo_tree

api = HfApi()
ds = "YuvrajSingh9886/Mathy"

# Top-level FT k>0 eval dumps from the cancelled max2048 path (already deleted once).
DELETE_PREFIXES = [
    "lm_eval/runs/gsm8k-k5-s7",
    "lm_eval/runs/gsm8k-k5-s42",
    "lm_eval/runs/gsm8k-k5-s1234",
    "lm_eval/runs/gsm8k-k3-s7",
    "lm_eval/runs/gsm8k-k3-s42",
    "lm_eval/runs/gsm8k-k3-s1234",
    "lm_eval/runs/mathy-sft-full-max2048-gsm8k-k5-3seeds",
    "lm_eval/runs/mathy-sft-full-max1472-gsm8k-k3-3seeds",
    "optuna/sft-gsm8k-lr-max2048",
    "optuna/sft-gsm8k-lr-max1472",
    "optuna/sft-lora-hpo-max2048",
    "trackio/mathy-sft-optuna-max2048",
    "trackio/mathy-sft-max2048",
    "sft/full-max2048",
    "sft/full-max1472",
]

# Never touch baseline tree or Round-1 artifacts.
KEEP_PREFIXES = (
    "lm_eval/runs/SmolLM2-360M-Instruct-reasoning-gsm8k-k1-5-3seeds",
    "lm_eval/runs/gsm8k-k0-",
    "optuna/sft-gsm8k-lr/",
    "optuna/sft-gsm8k-lr.db",
    "optuna/sft-lora-hpo",
    "trackio/mathy-sft/",
    "trackio/mathy-sft-lora-optuna",
    "sft/full/",
    "sft/lora/",
)

existing = {getattr(i, "path", str(i)) for i in list_repo_tree(ds, repo_type="dataset", recursive=False)}
# Also check one level under lm_eval/runs, optuna, trackio, sft
for prefix in ("lm_eval/runs", "optuna", "trackio", "sft"):
    try:
        for i in list_repo_tree(ds, repo_type="dataset", path_in_repo=prefix, recursive=False):
            existing.add(getattr(i, "path", str(i)))
    except Exception:
        pass

deleted = []
skipped = []
for pref in DELETE_PREFIXES:
    # exact folder or any existing path that equals prefix
    targets = [p for p in existing if p == pref or p.startswith(pref.rstrip("/") + "/")]
    if not targets and pref not in existing:
        # try delete_folder anyway (idempotent)
        try:
            api.delete_folder(repo_id=ds, path_in_repo=pref, repo_type="dataset")
            deleted.append(pref + " (forced)")
        except Exception as e:
            skipped.append(f"{pref}: absent ({type(e).__name__})")
        continue
    for t in sorted(set([pref] + targets)):
        if any(t.startswith(k) or k.startswith(t) for k in KEEP_PREFIXES if "max" not in k):
            # only block if it's clearly a keep tree without max*
            if "max2048" not in t and "max1472" not in t and "mathy-sft-full-max" not in t:
                if t.startswith("lm_eval/runs/SmolLM2") or t.startswith("lm_eval/runs/gsm8k-k0"):
                    skipped.append(f"{t}: keep")
                    continue
        try:
            api.delete_folder(repo_id=ds, path_in_repo=t, repo_type="dataset")
            deleted.append(t)
            print("deleted", t)
        except Exception as e:
            skipped.append(f"{t}: {type(e).__name__}: {e}")

# Models that should not exist from wiped FT
for mid in (
    "YuvrajSingh9886/mathy-sft-max2048",
    "YuvrajSingh9886/mathy-sft-max1472",
    "YuvrajSingh9886/mathy-sft-full-max2048",
):
    try:
        api.delete_repo(repo_id=mid, repo_type="model", missing_ok=True)
        deleted.append(f"model:{mid}")
        print("deleted model", mid)
    except Exception as e:
        skipped.append(f"model:{mid}: {type(e).__name__}")

print("DELETED", len(deleted))
for d in deleted:
    print(" ", d)
print("SKIPPED/ABSENT", len(skipped))
for s in skipped[:30]:
    print(" ", s)
PY
