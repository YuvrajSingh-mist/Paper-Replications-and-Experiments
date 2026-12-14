# TermDraw chat prompts for OpenEnv tool-calling GRPO / rollouts.
"""HF tasks ship raw ``prompt.txt``; we wrap with a system frame + submit tool instruction."""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """You are an ASCII diagram generator for TermDraw-Bench.

Rules:
- Prefer the `submit` tool to send your final ASCII diagram.
- Put only the diagram in `ascii_diagram` (no markdown fences, no prose).
- Keep labels exact when the task names them.
- Align arrows cleanly between boxes when connections are required.
- Prefer compact, readable layouts over decorative padding.
"""

TOOL_INSTRUCTION = (
    "Call the `submit` tool exactly once with your final ASCII diagram "
    "in the `ascii_diagram` argument. Do not wrap the diagram in markdown fences."
)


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
    tool_hint: bool = True,
) -> list[dict[str, str]]:
    """
    Chat messages for SFT (user+assistant) or GRPO/rollouts (user only).

    When ``assistant`` is set (reference ASCII), returns a full SFT example.
    """
    messages: list[dict[str, str]] = []
    if include_system:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    user = build_user_prompt(task)
    if tool_hint and assistant is None:
        user = TOOL_INSTRUCTION + "\n\n" + user
    messages.append({"role": "user", "content": user})
    if assistant is not None:
        messages.append({"role": "assistant", "content": assistant.rstrip() + "\n"})
    return messages
