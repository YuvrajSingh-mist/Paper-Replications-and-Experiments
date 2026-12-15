# Extract ASCII diagram text from a model completion.

from __future__ import annotations

import re

_TAG = re.compile(r"<ascii_diagram>(.*?)</ascii_diagram>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:ascii|text|plain)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_ascii_diagram(text: str) -> str:
    """Prefer <ascii_diagram> tags, then fenced blocks, else raw text."""
    raw = (text or "").strip()
    if not raw:
        return ""
    match = _TAG.search(raw)
    if match:
        return match.group(1).strip("\n") + "\n"
    match = _FENCE.search(raw)
    if match:
        return match.group(1).rstrip() + "\n"
    return raw if raw.endswith("\n") else raw + "\n"
