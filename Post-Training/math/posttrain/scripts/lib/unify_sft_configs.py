#!/usr/bin/env python3
"""Collapse SFT/LoRA/Optuna forks into one sft.yaml + one sft_optuna.yaml.

Safe to re-run. Does not start training. Intended after live k3/k4 Optunas finish
(see scripts/queue_config_unify.sh).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"

# Round-1 LoRA Optuna best (kept as defaults when lora.enabled).
LORA_DEFAULTS = {
    "enabled": False,
    "r": 16,
    "alpha": 128,
    "dropout": 0.05,
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    # Used by train/sweep when enabled=true (full-FT keeps top-level hub_model_id).
    "hub_model_id": "YuvrajSingh9886/mathy-sft-lora",
    "tracking_project": "mathy-sft-lora",
}

SEARCH_LORA = {
    "lora_r": {"type": "categorical", "choices": [8, 16, 32, 64]},
    "lora_alpha": {"type": "categorical", "choices": [16, 32, 64, 128]},
}

FORKS = [
    CONFIGS / "sft_optuna_k5.yaml",
    CONFIGS / "sft_lora.yaml",
    CONFIGS / "sft_lora_optuna.yaml",
]


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text()) or {}


def _dump(path: Path, data: dict) -> None:
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, default_flow_style=False) + "\n"
    )


def unify_sft_yaml(*, dry_run: bool) -> None:
    path = CONFIGS / "sft.yaml"
    cfg = _load(path)
    lora = dict(cfg.get("lora") or {})
    for k, v in LORA_DEFAULTS.items():
        lora.setdefault(k, v)
    lora["enabled"] = bool(lora.get("enabled", False))
    cfg["lora"] = lora
    # Drop stale pointer-only comment dependency on sft_lora.yaml (header rewritten below).
    if dry_run:
        print(f"[dry-run] would update {path} with lora.enabled={lora['enabled']}")
        return
    # Preserve human header: rewrite file with comment + yaml body.
    header = (
        "# TRL SFT on GSM8K — full-FT or LoRA (toggle lora.enabled).\n"
        "# Edit fields here — do not fork YAMLs per experiment.\n"
        "# Optuna: configs/sft_optuna.yaml (+ CLI --num-fewshot / --lora / --auto-study-paths).\n"
        "# Ask before changing max_length.\n"
    )
    body = yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False)
    path.write_text(header + body + ("\n" if not body.endswith("\n") else ""))
    print(f"updated {path}")


def unify_optuna_yaml(*, dry_run: bool) -> None:
    path = CONFIGS / "sft_optuna.yaml"
    cfg = _load(path)
    cfg["base_config"] = "configs/sft.yaml"
    cfg.setdefault("stage", "sft")
    # Keep current study block as the template; k/LoRA arms use CLI overrides.
    trial = cfg.setdefault("trial", {})
    trial.setdefault("data_overrides", {"num_fewshot": 3, "fewshot_seed": 7})
    search = cfg.setdefault("search", {})
    search.setdefault(
        "learning_rate",
        {"type": "float", "low": 1.0e-5, "high": 1.0e-3, "log": True},
    )
    # Optional dims — only merged into search when ./run.sh sweep --lora
    cfg["search_lora"] = SEARCH_LORA
    if dry_run:
        print(f"[dry-run] would update {path} (search_lora + base_config=sft.yaml)")
        return
    header = (
        "# Single SFT Optuna entrypoint (full-FT or LoRA).\n"
        "# Arms: --num-fewshot N --auto-study-paths | --study-tag … | --lora\n"
        "# Each arm must use its own study.name / .db / output_root (CLI sets these).\n"
    )
    body = yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False)
    path.write_text(header + body + ("\n" if not body.endswith("\n") else ""))
    print(f"updated {path}")


def remove_forks(*, dry_run: bool) -> None:
    for p in FORKS:
        if not p.exists():
            print(f"skip missing {p.relative_to(ROOT)}")
            continue
        if dry_run:
            print(f"[dry-run] would remove {p.relative_to(ROOT)}")
        else:
            p.unlink()
            print(f"removed {p.relative_to(ROOT)}")


def patch_after_sft(*, dry_run: bool) -> None:
    path = ROOT / "scripts" / "after_sft.sh"
    text = path.read_text()
    if "LORA_SWEEP_FLAGS" in text and "configs/sft_optuna.yaml" in text and "sft_lora_optuna" not in text:
        print(f"ok {path.name} already patched")
        return
    if dry_run:
        print(f"[dry-run] would patch {path}")
        return
    text = text.replace(
        'LORA_CONFIG="${LORA_CONFIG:-configs/sft_lora_optuna.yaml}"',
        'LORA_CONFIG="${LORA_CONFIG:-configs/sft_optuna.yaml}"\n'
        'LORA_SWEEP_FLAGS="${LORA_SWEEP_FLAGS:---lora --study-tag lora}"',
    )
    text = text.replace(
        "(CONFIG='${LORA_CONFIG}' ./run.sh sweep 2>&1 | tee outputs/optuna/sft-lora-hpo-console.log); \\",
        "(CONFIG='${LORA_CONFIG}' ./run.sh sweep ${LORA_SWEEP_FLAGS} 2>&1 | tee outputs/optuna/sft-lora-hpo-console.log); \\",
    )
    path.write_text(text)
    print(f"patched {path}")


def write_readme(*, dry_run: bool) -> None:
    path = CONFIGS / "README.md"
    content = """# Configs

**Rule:** edit fields in place. Ask before changing `max_length`. Do **not** fork YAML per experiment.

| File | Role |
| --- | --- |
| `sft.yaml` | SFT recipe — full-FT or LoRA (`lora.enabled`) |
| `sft_optuna.yaml` | Single Optuna entrypoint → `sft.yaml` |
| `grpo.yaml` / `eval.yaml` | GRPO + lm-eval |

## Optuna arms (same file, separate studies)

```bash
# Full-FT k-shot
CONFIG=configs/sft_optuna.yaml ./run.sh sweep --num-fewshot 5 --fewshot-seed 7 --auto-study-paths

# LoRA (enables peft + searches lr + r + alpha; own study db via --study-tag)
CONFIG=configs/sft_optuna.yaml ./run.sh sweep --lora --study-tag lora
```

rsync copies the whole tree; each Mini picks an arm with flags. GRPO Optuna stays a later stage.

Scripts: `./run.sh` · `sync_minis.sh` · `queue_config_unify.sh` · `hub.sh`.
"""
    if dry_run:
        print(f"[dry-run] would rewrite {path}")
        return
    path.write_text(content)
    print(f"updated {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-forks", action="store_true", help="Update unified files but do not delete forks")
    args = ap.parse_args()

    unify_sft_yaml(dry_run=args.dry_run)
    unify_optuna_yaml(dry_run=args.dry_run)
    patch_after_sft(dry_run=args.dry_run)
    write_readme(dry_run=args.dry_run)
    if not args.keep_forks:
        remove_forks(dry_run=args.dry_run)
    flag = ROOT / "outputs" / "handoff" / "config_unify_done"
    if not args.dry_run:
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.write_text("ok\n")
        print(f"flag → {flag}")


if __name__ == "__main__":
    main()
