# SPDX-License-Identifier: BSD-3-Clause
"""Data models for the TermDraw OpenEnv environment (from ``openenv init``)."""

from __future__ import annotations

from typing import Any, Optional

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


class TermdrawAction(Action):
    """Submit a final ASCII diagram for TermDraw-Bench GEval scoring."""

    ascii_diagram: str = Field(
        ...,
        description="Plain-text ASCII diagram only (no markdown fences).",
    )


class TermdrawObservation(Observation):
    """Observation for a single-turn TermDraw episode."""

    prompt: Optional[str] = Field(
        default=None,
        description="Task prompt shown on reset (None after a scored step).",
    )
    score: Optional[float] = Field(
        default=None,
        description="geval_score = structural + semantics in [0, 2].",
    )
    structural_score: Optional[float] = Field(
        default=None,
        description="Harness structural score in [0, 1] (all-or-nothing assertion checks).",
    )
    semantics_score: Optional[float] = Field(
        default=None,
        description="Judge semantics_score in [0, 1].",
    )
    task_id: Optional[str] = Field(default=None, description="TermDraw task id.")
    category: Optional[str] = Field(default=None, description="Task category.")
    score_breakdown: Optional[dict[str, Any]] = Field(
        default=None,
        description="Full GEval breakdown (components, reason, provider).",
    )
