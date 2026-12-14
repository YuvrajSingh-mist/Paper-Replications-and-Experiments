# SPDX-License-Identifier: BSD-3-Clause
"""Exact TermDraw-Bench structural / semantic score harness (from judge_schema.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict


class StructuralObservations(BaseModel):
    model_config = ConfigDict(extra="forbid")

    required_labels_present: list[str]
    entity_count_observed: int
    required_edges_present: list[dict[str, str]]
    required_edge_labels_present: list[str] = []
    preserved_elements_present: list[str] = []


class SemanticsObservations(BaseModel):
    model_config = ConfigDict(extra="forbid")

    semantics_score: float
    connections_correct: int
    text_inside_nodes_correct: int
    text_centered_in_nodes: int
    layout_matches_prompt: int
    labels_spelled_correct: int
    arrows_cleanly_aligned: int


class JudgeResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str
    structural_observations: StructuralObservations
    semantics: SemanticsObservations


SYSTEM_PROMPT = (
    "You are a strict, consistent ASCII-diagram benchmark judge. "
    "Return a valid JudgeResult object. "
    "Write `reason` first: think step by step about what you actually observe in the "
    "images before deciding any score. Do not decide the scores first and rationalize "
    "them afterward. "
    "Structural judging means extracting factual evidence about the candidate diagram: "
    "which required labels are present, how many entities are present, which required "
    "edges are present, and for editing tasks, all of what is previously mentioned AND which required edge labels and preserved "
    "elements are present. Report only those observations and let the harness compare "
    "them against the task assertions to compute the structural score. "
    "Semantic judging means evaluating whether the candidate diagram actually follows "
    "the requested architecture and visual intent: connections are correct, node text "
    "is correct, text is centered, labels are spelled correctly, arrows are cleanly "
    "aligned, and the overall layout matches the prompt and reference image. "
    "Judge only against the stated rubric and task prompt — do not reward a diagram for "
    "being more elaborate, longer, or more visually elaborate than what was asked for, and "
    "do not penalize a correct, minimal diagram for being simple. Apply the same standard "
    "regardless of how confident or verbose the diagram or its labels look. "
    "Return both the binary semantic rubric fields and a direct `semantics_score` from "
    "0.0 to 1.0 based on that semantic judgment. "
    "Keep `reason` concise but concrete — cite what you actually saw, not generic praise "
    "or criticism."
)


def normalize_label_set(items: list[str]) -> set[str]:
    return {item.strip().lower() for item in items if item.strip()}


def normalize_edge_set(edges: list[dict[str, str]]) -> set[tuple[str, str]]:
    normalized: set[tuple[str, str]] = set()
    for edge in edges:
        src = edge.get("from", "").strip().lower()
        dst = edge.get("to", "").strip().lower()
        if src and dst:
            normalized.add((src, dst))
    return normalized


def structural_score_from_assertions(
    assertions: dict[str, Any],
    observations: StructuralObservations,
) -> tuple[float, dict[str, float]]:
    """All-or-nothing component checks, then average — exact bench rule."""
    components: dict[str, float] = {}

    required_labels = assertions.get("required_labels", [])
    required_labels_present = normalize_label_set(observations.required_labels_present)
    if required_labels:
        components["required_labels"] = (
            1.0 if normalize_label_set(required_labels) <= required_labels_present else 0.0
        )

    expected_entity_count = assertions.get("entity_count", 0)
    components["entity_count"] = (
        1.0 if observations.entity_count_observed == expected_entity_count else 0.0
    )

    required_edges = assertions.get("required_edges", [])
    if required_edges:
        components["required_edges"] = (
            1.0
            if normalize_edge_set(required_edges)
            <= normalize_edge_set(observations.required_edges_present)
            else 0.0
        )

    editing = assertions.get("editing", {}) or {}
    required_edge_labels = assertions.get(
        "required_edge_labels",
        editing.get("required_edge_labels", []),
    )
    if required_edge_labels:
        components["required_edge_labels"] = (
            1.0
            if normalize_label_set(required_edge_labels)
            <= normalize_label_set(observations.required_edge_labels_present)
            else 0.0
        )

    preserved_elements = assertions.get(
        "preserved_elements",
        editing.get("preserved_elements", []),
    )
    if preserved_elements:
        components["preserved_elements"] = (
            1.0
            if normalize_label_set(preserved_elements)
            <= normalize_label_set(observations.preserved_elements_present)
            else 0.0
        )

    if not components:
        return 0.0, {}
    return sum(components.values()) / len(components), components


def structural_score_from_observations(
    task_dir: Path,
    observations: StructuralObservations,
) -> tuple[float, dict[str, float]]:
    assertions = json.loads((task_dir / "assertions.json").read_text())
    return structural_score_from_assertions(assertions, observations)


def semantics_score_from_observations(
    observations: SemanticsObservations,
) -> tuple[float, dict[str, float | int]]:
    semantics_score = max(0.0, min(1.0, float(observations.semantics_score)))
    components = {
        "semantics_score": semantics_score,
        "connections_correct": 1 if observations.connections_correct else 0,
        "text_inside_nodes_correct": 1 if observations.text_inside_nodes_correct else 0,
        "text_centered_in_nodes": 1 if observations.text_centered_in_nodes else 0,
        "layout_matches_prompt": 1 if observations.layout_matches_prompt else 0,
        "labels_spelled_correct": 1 if observations.labels_spelled_correct else 0,
        "arrows_cleanly_aligned": 1 if observations.arrows_cleanly_aligned else 0,
    }
    return semantics_score, components
