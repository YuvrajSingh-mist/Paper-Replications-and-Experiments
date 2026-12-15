# Load / stage TermDraw public HF tasks for Verifiers GEval scoring.
"""Source: YuvrajSingh9886/asciitermdraw-bench-public (12 example tasks)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

HF_DATASET = "YuvrajSingh9886/asciitermdraw-bench-public"

PUBLIC_TASKS = [
    ("box-layout-basics", "easy", "0.1"),
    ("box-layout-basics", "medium", "0.2"),
    ("box-layout-basics", "hard", "0.3"),
    ("diagram-editing", "easy", "0.4"),
    ("diagram-editing", "medium", "0.5"),
    ("diagram-editing", "hard", "0.6"),
    ("network-topology-diagrams", "easy", "0.7"),
    ("network-topology-diagrams", "medium", "0.8"),
    ("network-topology-diagrams", "hard", "0.9"),
    ("software-architecture-diagrams", "easy", "0.10"),
    ("software-architecture-diagrams", "medium", "0.11"),
    ("software-architecture-diagrams", "hard", "0.12"),
]


def _download(repo_path: str, cache_dir: str | None = None) -> Path:
    return Path(
        hf_hub_download(
            repo_id=HF_DATASET,
            repo_type="dataset",
            filename=repo_path,
            cache_dir=cache_dir,
        )
    )


def _try_download(repo_path: str, cache_dir: str | None = None) -> Path | None:
    try:
        return _download(repo_path, cache_dir)
    except Exception:
        return None


def stage_task_dir(
    category: str,
    difficulty: str,
    task_id: str,
    *,
    stage_root: Path,
    cache_dir: str | None = None,
) -> Path:
    """Materialize a bench-shaped task folder for GEval (assertions, PNGs, judge prompt)."""
    base = f"{category}/{difficulty}/{task_id}"
    out = stage_root / category / difficulty / task_id
    out.mkdir(parents=True, exist_ok=True)

    for name in (
        "prompt.txt",
        "assertions.json",
        "reference.ascii",
        "reference.png",
        "vlm_judge_prompt.txt",
    ):
        src = _download(f"{base}/{name}", cache_dir)
        _copy_overwrite(src, out / name)

    for optional in (
        "prompt_text_models.txt",
        "source.ascii",
        "source.png",
    ):
        src = _try_download(f"{base}/{optional}", cache_dir)
        if src is not None:
            _copy_overwrite(src, out / optional)

    return out


def _copy_overwrite(src: Path, dest: Path) -> None:
    """HF hub cache files are often mode 0444; unlink before copy so re-stage works."""
    if dest.exists():
        dest.chmod(0o644)
        dest.unlink()
    shutil.copyfile(src, dest)
    dest.chmod(0o644)


def load_tasks(
    categories: list[str] | None = None,
    *,
    cache_dir: str | None = None,
    stage_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch each public task and stage a local GEval-ready task_dir."""
    if stage_root is None:
        stage_root = Path.cwd() / "outputs" / "tasks_cache"
    stage_root = Path(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for category, difficulty, task_id in PUBLIC_TASKS:
        if categories and category not in categories:
            continue
        task_dir = stage_task_dir(
            category, difficulty, task_id, stage_root=stage_root, cache_dir=cache_dir
        )
        prompt = (task_dir / "prompt.txt").read_text(encoding="utf-8").strip()
        text_prompt = task_dir / "prompt_text_models.txt"
        if text_prompt.exists():
            prompt = text_prompt.read_text(encoding="utf-8").strip()
        rows.append(
            {
                "task_id": task_id,
                "category": category,
                "difficulty": difficulty,
                "prompt": prompt,
                "reference_ascii": (task_dir / "reference.ascii").read_text(encoding="utf-8"),
                "assertions": json.loads((task_dir / "assertions.json").read_text(encoding="utf-8")),
                "task_dir": str(task_dir.resolve()),
                "path": f"{category}/{difficulty}/{task_id}",
            }
        )
    return rows
