# Load TermDraw public HF tasks into SFT / GRPO datasets.
"""Source: YuvrajSingh9886/asciitermdraw-bench-public (12 example tasks)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from datasets import Dataset
from huggingface_hub import hf_hub_download

from termdraw_rl.prompts.termdraw import build_messages

HF_DATASET = "YuvrajSingh9886/asciitermdraw-bench-public"

# Website / HF layout: category/difficulty/task_id/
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


def _download_text(repo_path: str, cache_dir: str | None = None) -> str:
    local = hf_hub_download(
        repo_id=HF_DATASET,
        repo_type="dataset",
        filename=repo_path,
        cache_dir=cache_dir,
    )
    return Path(local).read_text(encoding="utf-8")


def load_tasks(
    categories: list[str] | None = None,
    cache_dir: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch each public task's prompt, reference ASCII, and assertions."""
    rows: list[dict[str, Any]] = []
    for category, difficulty, task_id in PUBLIC_TASKS:
        if categories and category not in categories:
            continue
        base = f"{category}/{difficulty}/{task_id}"
        prompt = _download_text(f"{base}/prompt.txt", cache_dir).strip()
        # Editing tasks: prefer text-model prompt if present (embeds source.ascii).
        text_prompt_path = f"{base}/prompt_text_models.txt"
        try:
            prompt = _download_text(text_prompt_path, cache_dir).strip()
        except Exception:
            pass
        reference = _download_text(f"{base}/reference.ascii", cache_dir)
        assertions = json.loads(_download_text(f"{base}/assertions.json", cache_dir))
        source_ascii = None
        try:
            source_ascii = _download_text(f"{base}/source.ascii", cache_dir)
        except Exception:
            pass
        rows.append(
            {
                "task_id": task_id,
                "category": category,
                "difficulty": difficulty,
                "prompt": prompt,
                "reference_ascii": reference,
                "assertions": assertions,
                "source_ascii": source_ascii,
                "path": base,
            }
        )
    return rows


def tasks_to_sft_dataset(tasks: list[dict[str, Any]]) -> Dataset:
    """Chat SFT rows: system+user prompt, assistant=reference ASCII."""
    messages = []
    for t in tasks:
        messages.append(
            {
                "messages": build_messages(t, assistant=t["reference_ascii"]),
                "task_id": t["task_id"],
                "category": t["category"],
                "difficulty": t["difficulty"],
                "assertions_json": json.dumps(t["assertions"]),
            }
        )
    return Dataset.from_list(messages)


def tasks_to_grpo_dataset(tasks: list[dict[str, Any]], repeats: int = 1) -> Dataset:
    """GRPO rows for OpenEnv ``environment_factory``.

    ``prompt`` is the chat seed; ``reset(**row)`` also gets ``task_prompt`` /
    ``assertions_json`` so the OpenEnv server can score ``submit``.
    """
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
                }
            )
    return Dataset.from_list(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download / preview TermDraw public tasks.")
    parser.add_argument("--out", type=str, default="outputs/tasks_preview.jsonl")
    parser.add_argument("--cache-dir", type=str, default=None)
    args = parser.parse_args(argv)

    tasks = load_tasks(cache_dir=args.cache_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps({k: v for k, v in t.items() if k != "source_ascii"}) + "\n")
    print(f"wrote {len(tasks)} tasks → {out}")


if __name__ == "__main__":
    main()
