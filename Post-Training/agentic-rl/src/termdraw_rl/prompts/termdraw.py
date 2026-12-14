# TermDraw chat prompts for SFT / GRPO / rollouts.
"""HF tasks ship raw ``prompt.txt`` text; we wrap it with a stable system frame."""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """You are an ASCII diagram generator for TermDraw-Bench.

Rules:
- Output only the final ASCII diagram (no markdown fences, no prose).
- Use box-drawing / plain ASCII characters that match the task.
- Keep labels exact when the task names them.
- Align arrows cleanly between boxes when connections are required.
- Prefer compact, readable layouts over decorative padding.
"""


def wrap_task_prompt(task_prompt: str) -> str:
    """Normalize HF task prompt text (strip + ensure trailing newline)."""
    return (task_prompt or "").strip() + "\n"


def build_user_prompt(task: dict[str, Any] | str) -> str:
    """User turn from a task dict (``prompt`` key) or raw string."""
    if isinstance(task, str):
        return wrap_task_prompt(task)
    return wrap_task_prompt(str(task.get("prompt") or ""))


def build_messages(
    task: dict[str, Any] | str,
    *,
    assistant: str | None = None,
    include_system: bool = True,
) -> list[dict[str, str]]:
    """
    Chat messages for SFT (user+assistant) or GRPO/rollouts (user only).

    When ``assistant`` is set (reference ASCII), returns a full SFT example.
    """
    messages: list[dict[str, str]] = []
    if include_system:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    messages.append({"role": "user", "content": build_user_prompt(task)})
    if assistant is not None:
        messages.append({"role": "assistant", "content": assistant.rstrip() + "\n"})
    return messages
