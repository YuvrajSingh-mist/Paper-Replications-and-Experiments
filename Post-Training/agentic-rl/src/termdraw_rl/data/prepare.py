# Load TermDraw public HF tasks into SFT / GRPO datasets (+ GEval asset staging).
"""Source: YuvrajSingh9886/asciitermdraw-bench-public (12 example tasks)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from datasets import Dataset
from huggingface_hub import hf_hub_download

from termdraw_rl.prompts.messages import build_messages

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


def _download_text(repo_path: str, cache_dir: str | None = None) -> str:
    return _download(repo_path, cache_dir).read_text(encoding="utf-8")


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
        shutil.copy2(src, out / name)

    for optional in (
        "prompt_text_models.txt",
        "source.ascii",
        "source.png",
    ):
        src = _try_download(f"{base}/{optional}", cache_dir)
        if src is not None:
            shutil.copy2(src, out / optional)

    return out


def load_tasks(
    categories: list[str] | None = None,
    cache_dir: str | None = None,
    stage_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch each public task and stage a local GEval-ready task_dir."""
    if stage_root is None:
        stage_root = Path(__file__).resolve().parents[3] / "outputs" / "tasks_cache"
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
        assertions = json.loads((task_dir / "assertions.json").read_text(encoding="utf-8"))
        reference = (task_dir / "reference.ascii").read_text(encoding="utf-8")
        vlm = (task_dir / "vlm_judge_prompt.txt").read_text(encoding="utf-8")
        source_ascii = None
        if (task_dir / "source.ascii").exists():
            source_ascii = (task_dir / "source.ascii").read_text(encoding="utf-8")
        rows.append(
            {
                "task_id": task_id,
                "category": category,
                "difficulty": difficulty,
                "prompt": prompt,
                "reference_ascii": reference,
                "assertions": assertions,
                "vlm_judge_prompt": vlm,
                "source_ascii": source_ascii,
                "task_dir": str(task_dir.resolve()),
                "reference_png_path": str((task_dir / "reference.png").resolve()),
                "source_png_path": str((task_dir / "source.png").resolve())
                if (task_dir / "source.png").exists()
                else None,
                "path": f"{category}/{difficulty}/{task_id}",
            }
        )
    return rows


def tasks_to_sft_dataset(tasks: list[dict[str, Any]]) -> Dataset:
    messages = []
    for t in tasks:
        messages.append(
            {
                "messages": build_messages(t, assistant=t["reference_ascii"]),
                "task_id": t["task_id"],
                "category": t["category"],
                "difficulty": t["difficulty"],
                "assertions_json": json.dumps(t["assertions"]),
                "task_dir": t["task_dir"],
            }
        )
    return Dataset.from_list(messages)


def tasks_to_grpo_dataset(tasks: list[dict[str, Any]], repeats: int = 1) -> Dataset:
    """GRPO rows: chat prompt + task_dir for OpenEnv GEval ``submit``."""
    rows = []
    for _ in range(max(1, repeats)):
        for t in tasks:
            rows.append(
                {
                    "prompt": build_messages(t, tool_hint=True),
                    "task_prompt": t["prompt"],
                    "task_id": t["task_id"],
                    "category": t["category"],
                    "difficulty": t["difficulty"],
                    "assertions_json": json.dumps(t["assertions"]),
                    "reference_ascii": t["reference_ascii"],
                    "task_dir": t["task_dir"],
                    "vlm_judge_prompt": t["vlm_judge_prompt"],
                    "reference_png_path": t["reference_png_path"],
                    "source_png_path": t.get("source_png_path"),
                    "source_ascii": t.get("source_ascii"),
                }
            )
    return Dataset.from_list(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download / stage TermDraw public tasks.")
    parser.add_argument("--out", type=str, default="outputs/tasks_preview.jsonl")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--stage-root", type=str, default="outputs/tasks_cache")
    args = parser.parse_args(argv)

    tasks = load_tasks(cache_dir=args.cache_dir, stage_root=args.stage_root)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for t in tasks:
            slim = {k: v for k, v in t.items() if k not in {"source_ascii", "vlm_judge_prompt"}}
            f.write(json.dumps(slim) + "\n")
    print(f"wrote {len(tasks)} tasks → {out}")


if __name__ == "__main__":
    main()
