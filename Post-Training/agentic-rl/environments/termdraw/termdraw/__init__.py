"""TermDraw Verifiers taskset package (id: ``termdraw``)."""

from __future__ import annotations

from typing import Any

__all__ = ["TermDrawTaskset"]


def __getattr__(name: str) -> Any:
    if name == "TermDrawTaskset":
        from termdraw.taskset import TermDrawTaskset

        return TermDrawTaskset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
