"""Prompt and completion message formatting helpers for Trackio logs."""

from __future__ import annotations

from typing import Any


def as_text(messages_or_str: Any) -> str:
    """Flatten chat message lists or strings into readable text."""
    if isinstance(messages_or_str, list):
        parts: list[str] = []
        for m in messages_or_str:
            if isinstance(m, dict):
                role = m.get("role", "")
                content = m.get("content", "")
                if isinstance(content, list):
                    content = " ".join(str(b.get("text", b)) if isinstance(b, dict) else str(b) for b in content)
                parts.append(f"{role}: {content}")
            else:
                parts.append(str(m))
        return "\n".join(parts)
    return str(messages_or_str)


def as_messages(prompt: Any, completion: Any) -> list[dict[str, Any]]:
    """Build OpenAI-style messages for a Trackio Trace."""
    messages: list[dict[str, Any]] = []
    if isinstance(prompt, list):
        for m in prompt:
            if isinstance(m, dict) and "role" in m:
                content = m.get("content", "")
                if isinstance(content, list):
                    content = " ".join(str(b.get("text", b)) if isinstance(b, dict) else str(b) for b in content)
                messages.append({"role": str(m["role"]), "content": str(content)})
            else:
                messages.append({"role": "user", "content": str(m)})
    else:
        messages.append({"role": "user", "content": str(prompt)})

    if isinstance(completion, list):
        for m in completion:
            if isinstance(m, dict) and m.get("role") == "assistant":
                content = m.get("content", "")
                if isinstance(content, list):
                    content = " ".join(str(b.get("text", b)) if isinstance(b, dict) else str(b) for b in content)
                messages.append({"role": "assistant", "content": str(content)})
                return messages
        messages.append({"role": "assistant", "content": as_text(completion)})
    else:
        messages.append({"role": "assistant", "content": str(completion)})
    return messages


def strip_images(messages: Any) -> Any:
    """Strip image payloads via TRL helper when available."""
    try:
        from trl.trainer.utils import strip_images_from_messages

        return strip_images_from_messages(messages)
    except Exception:  # noqa: BLE001
        return messages
