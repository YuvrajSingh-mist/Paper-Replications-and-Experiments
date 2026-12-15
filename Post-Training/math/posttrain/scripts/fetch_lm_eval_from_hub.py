#!/usr/bin/env python3
"""Download real Mathy lm_eval shards from Hub into /tmp and link into outputs/lm_eval.

No invented scores — only Hub artifacts. Use before `sync_worklog.py scores` if local
eval dirs were deleted after upload.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

HUB = Path("/tmp/mathy-hub-lm_eval")
CLEAN = Path("/tmp/mathy-lm_eval-clean")
OUT = Path("outputs/lm_eval")


def _copy_shard(src_dir: Path, dst_shard: Path) -> None:
    dst_shard.mkdir(parents=True, exist_ok=True)
    model_dst = dst_shard / "model"
    model_dst.mkdir(exist_ok=True)
    for f in list(src_dir.glob("answers_gsm8k.json")) + list(src_dir.glob("results_*.json")):
        shutil.copy2(f, model_dst / f.name)
    if not list(model_dst.glob("answers_gsm8k.json")):
        raise SystemExit(f"missing answers in {src_dir}")


def _relink(name: str, src: Path) -> None:
    dst = OUT / name
    if dst.is_symlink() or dst.is_file():
        dst.unlink()
    elif dst.is_dir():
        shutil.rmtree(dst)
    os.symlink(src.resolve(), dst)
    n = len(list(dst.rglob("answers_gsm8k.json")))
    print(f"linked {dst} ← {src} (answers={n})")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="YuvrajSingh9886/Mathy",
        repo_type="dataset",
        local_dir=str(HUB),
        allow_patterns=[
            "lm_eval/runs/SmolLM2-360M-Instruct-reasoning-gsm8k-k1-5-3seeds/**",
            "lm_eval/runs/gsm8k-k0-s*/**",
            "lm_eval/runs/mathy-sft-lora-gsm8k-k0-3seeds/**",
            "lm_eval/runs/mathy-sft-full-k*-gsm8k-k*-3seeds/**",
        ],
    )
    runs = HUB / "lm_eval" / "runs"
    if CLEAN.exists():
        shutil.rmtree(CLEAN)
    CLEAN.mkdir()

    # Base (+ k=0 add-on)
    base = CLEAN / "SmolLM2-360M-Instruct-reasoning-gsm8k-k1-5-3seeds"
    base.mkdir()
    src_base = runs / "SmolLM2-360M-Instruct-reasoning-gsm8k-k1-5-3seeds"
    for shard in sorted(src_base.glob("gsm8k-k*-s*")):
        hits = [h for h in shard.rglob("answers_gsm8k.json") if "HuggingFaceTB" in str(h) or "SmolLM2" in str(h)]
        if not hits:
            hits = list(shard.rglob("answers_gsm8k.json"))
        if not hits:
            continue
        _copy_shard(hits[0].parent, base / shard.name)
    for seed in (7, 42, 1234):
        src = runs / f"gsm8k-k0-s{seed}" / "HuggingFaceTB__SmolLM2-360M-Instruct"
        if src.is_dir():
            _copy_shard(src, base / f"gsm8k-k0-s{seed}")

    # full-FT k=0 (nested under loose gsm8k-k0-s*)
    full = CLEAN / "mathy-sft-full-gsm8k-k0-5-3seeds"
    full.mkdir()
    for seed in (7, 42, 1234):
        src = runs / f"gsm8k-k0-s{seed}" / "outputs__sft-gsm8k-full__final"
        _copy_shard(src, full / f"gsm8k-k0-s{seed}")
        res = json.loads(next(src.glob("results_*.json")).read_text())
        m = (res.get("results") or {}).get("gsm8k") or {}
        print(f"full-FT k0 s{seed} strict={m.get('exact_match,strict-match')}")

    # LoRA k=0
    lora = CLEAN / "mathy-sft-lora-gsm8k-k0-5-3seeds"
    lora.mkdir()
    for shard in sorted((runs / "mathy-sft-lora-gsm8k-k0-3seeds").glob("gsm8k-k0-s*")):
        hits = list(shard.rglob("answers_gsm8k.json"))
        _copy_shard(hits[0].parent, lora / shard.name)

    # k-shot full packs already on Hub
    for d in sorted(runs.glob("mathy-sft-full-k*-gsm8k-k*-3seeds")):
        dst = CLEAN / d.name
        dst.mkdir()
        for shard in sorted(d.glob("gsm8k-k*-s*")):
            hits = list(shard.rglob("answers_gsm8k.json"))
            if hits:
                _copy_shard(hits[0].parent, dst / shard.name)

    _relink(base.name, base)
    _relink(full.name, full)
    _relink(lora.name, lora)
    for d in sorted(CLEAN.glob("mathy-sft-full-k*-gsm8k-k*-3seeds")):
        _relink(d.name, d)
    print("done — run: uv run python scripts/sync_worklog.py scores")


if __name__ == "__main__":
    main()
