"""Package and push lm-eval run artifacts to a Hugging Face *dataset* repo.

Layout on the Hub (Mathy umbrella dataset)::

    README.md
    lm_eval/manifest.json
    lm_eval/runs/<run_name>/...   # results_*.json, samples_*.jsonl, answers_*.json, logs
    optuna/...                    # LR sweeps (uploaded separately)

Set ``hf_eval_dataset`` in ``configs/eval.yaml`` (or ``HF_EVAL_DATASET``) to enable
auto-upload after each ``eval`` run finishes. Requires ``hf auth login`` / ``HF_TOKEN``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("posttrain.eval.artifacts")

DEFAULT_REPO = "YuvrajSingh9886/Mathy"
LM_EVAL_PREFIX = "lm_eval"
SKIP_RUN_PREFIXES = ("bench-",)
SKIP_RUN_SUBSTRINGS = ("-partial-",)


def _repo_id() -> str | None:
    env = os.environ.get("HF_EVAL_DATASET") or os.environ.get("HF_EVAL_DATASET_REPO")
    if env is not None:
        env = env.strip()
        return env or None
    return DEFAULT_REPO


def should_skip_run_dir(name: str) -> bool:
    if name.startswith("."):
        return True
    if any(name.startswith(p) for p in SKIP_RUN_PREFIXES):
        return True
    if any(s in name for s in SKIP_RUN_SUBSTRINGS):
        return True
    return False


def collect_run_dirs(lm_eval_root: Path) -> list[Path]:
    if not lm_eval_root.is_dir():
        return []
    return sorted(
        p
        for p in lm_eval_root.iterdir()
        if p.is_dir() and not should_skip_run_dir(p.name)
    )


def build_manifest(run_dirs: list[Path], repo_id: str) -> dict[str, Any]:
    runs = []
    for run in run_dirs:
        files = [
            str(p.relative_to(run)).replace("\\", "/")
            for p in run.rglob("*")
            if p.is_file()
        ]
        runs.append(
            {
                "name": run.name,
                "n_files": len(files),
                "files": sorted(files)[:500],  # cap listing
                "truncated": len(files) > 500,
            }
        )
    return {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_runs": len(runs),
        "runs": runs,
    }


def write_dataset_card(dest: Path, manifest: dict[str, Any]) -> None:
    run_lines = "\n".join(f"- `{r['name']}` ({r['n_files']} files)" for r in manifest["runs"])
    card = f"""---
license: mit
task_categories:
  - text-generation
tags:
  - lm-eval
  - gsm8k
  - smollm2
  - mathy
  - evaluation
pretty_name: Mathy — post-train artifacts
---

# Mathy

Umbrella dataset for the **Mathy** project (SmolLM2-360M-Instruct → GSM8K
`<reasoning>` / `<answer>` post-training).

Trained checkpoints go to separate model repos: [`mathy-sft`](https://huggingface.co/YuvrajSingh9886/mathy-sft),
[`mathy-grpo`](https://huggingface.co/YuvrajSingh9886/mathy-grpo) (when pushed).

## lm-eval runs

{run_lines or "_none_"}

## Layout

```text
lm_eval/runs/<run_name>/...
lm_eval/manifest.json
optuna/...
README.md
```

Auto-uploaded after each `uv run eval` when `hf_eval_dataset` is set in `configs/eval.yaml`.
"""
    (dest / "README.md").write_text(card)


def stage_runs(
    run_dirs: list[Path],
    staging: Path,
    *,
    clean: bool = True,
) -> Path:
    """Copy run dirs into ``staging/lm_eval/runs/<name>/`` and write card + manifest."""
    if clean and staging.exists():
        shutil.rmtree(staging)
    runs_root = staging / LM_EVAL_PREFIX / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    for run in run_dirs:
        dest = runs_root / run.name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(
            run,
            dest,
            ignore=shutil.ignore_patterns("*.tmp", ".DS_Store", "monitor.pids", "MONITOR.md"),
        )
    return staging


def push_staging(staging: Path, repo_id: str, *, private: bool = False) -> str:
    from huggingface_hub import HfApi, login

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        login(token=token, add_to_git_credential=False)

    api = HfApi()
    try:
        api.whoami()
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "Not logged in to Hugging Face. Run `hf auth login` or set HF_TOKEN, then retry."
        ) from exc

    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    # Root card lives at dataset root; lm_eval/ subtree uploaded with it.
    api.upload_folder(
        folder_path=str(staging),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"lm_eval artifacts {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
    )
    return f"https://huggingface.co/datasets/{repo_id}"


def push_lm_eval_root(
    lm_eval_root: Path,
    *,
    repo_id: str | None = None,
    staging: Path | None = None,
    private: bool = False,
    only: list[str] | None = None,
) -> str:
    """Stage all (or selected) runs under ``lm_eval_root`` and push to the Hub."""
    repo = repo_id or _repo_id()
    if not repo:
        raise SystemExit("no dataset repo id (set hf_eval_dataset / HF_EVAL_DATASET)")

    runs = collect_run_dirs(lm_eval_root)
    if only:
        want = set(only)
        runs = [r for r in runs if r.name in want]
    if not runs:
        raise SystemExit(f"no run dirs to upload under {lm_eval_root}")

    stage = staging or (lm_eval_root.parent / "_hf_eval_staging")
    stage_runs(runs, stage, clean=True)
    manifest = build_manifest(runs, repo)
    lm_root = stage / LM_EVAL_PREFIX
    lm_root.mkdir(parents=True, exist_ok=True)
    (lm_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    write_dataset_card(stage, manifest)
    url = push_staging(stage, repo, private=private)
    logger.info("pushed %d runs → %s", len(runs), url)
    return url


def push_single_run(
    run_dir: Path | str,
    *,
    repo_id: str | None = None,
    private: bool = False,
) -> str | None:
    """Upload one finished eval output folder into ``lm_eval/runs/<name>/`` on Mathy.

    Returns Hub URL, or ``None`` if upload is disabled / skipped.
    """
    run_dir = Path(run_dir)
    repo = repo_id or _repo_id()
    if not repo:
        logger.info("hf_eval_dataset unset — skip Hub upload")
        return None
    if should_skip_run_dir(run_dir.name):
        logger.info("skip Hub upload for %s", run_dir.name)
        return None
    if not run_dir.is_dir():
        logger.warning("run dir missing, skip upload: %s", run_dir)
        return None

    from huggingface_hub import HfApi, login

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        login(token=token, add_to_git_credential=False)

    api = HfApi()
    try:
        api.whoami()
    except Exception as exc:  # noqa: BLE001
        logger.warning("HF auth missing — skip upload (%s). Run: hf auth login", exc)
        return None

    api.create_repo(repo_id=repo, repo_type="dataset", private=private, exist_ok=True)
    path_in_repo = f"{LM_EVAL_PREFIX}/runs/{run_dir.name}"
    api.upload_folder(
        folder_path=str(run_dir),
        path_in_repo=path_in_repo,
        repo_id=repo,
        repo_type="dataset",
        commit_message=f"add/update run {run_dir.name}",
        ignore_patterns=["*.tmp", ".DS_Store", "monitor.pids", "MONITOR.md"],
    )
    url = f"https://huggingface.co/datasets/{repo}/tree/main/{path_in_repo}"
    logger.info("uploaded run → %s", url)
    return url


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("outputs/lm_eval"),
        help="Local lm-eval outputs root",
    )
    ap.add_argument("--repo", type=str, default=None, help="HF dataset repo id")
    ap.add_argument("--private", action="store_true")
    ap.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional run directory names to include",
    )
    ap.add_argument(
        "--run",
        type=Path,
        default=None,
        help="Upload a single run dir (instead of full root sync)",
    )
    args = ap.parse_args()
    if args.run:
        url = push_single_run(args.run, repo_id=args.repo, private=args.private)
    else:
        url = push_lm_eval_root(
            args.root,
            repo_id=args.repo,
            private=args.private,
            only=args.only,
        )
    print(url or "(skipped)")


if __name__ == "__main__":
    main()
