# SPDX-License-Identifier: BSD-3-Clause
"""TermDraw Environment Client (OpenEnv ``EnvClient``)."""

from __future__ import annotations

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import TermdrawAction, TermdrawObservation


class TermdrawEnv(EnvClient[TermdrawAction, TermdrawObservation, State]):
    """
    Client for the TermDraw OpenEnv server.

    Example:
        >>> with TermdrawEnv(base_url="http://localhost:8000").sync() as client:
        ...     result = client.reset(
        ...         prompt="Draw Browser -> CDN",
        ...         assertions_json='{"required_labels":["Browser","CDN"]}',
        ...     )
        ...     result = client.step(TermdrawAction(ascii_diagram="[Browser]->[CDN]"))
        ...     print(result.reward)
    """

    def _step_payload(self, action: TermdrawAction) -> Dict:
        return {"ascii_diagram": action.ascii_diagram}

    def _parse_result(self, payload: Dict) -> StepResult[TermdrawObservation]:
        obs_data = payload.get("observation", {})
        observation = TermdrawObservation(
            prompt=obs_data.get("prompt"),
            score=obs_data.get("score"),
            structural_score=obs_data.get("structural_score"),
            semantics_score=obs_data.get("semantics_score"),
            task_id=obs_data.get("task_id"),
            category=obs_data.get("category"),
            score_breakdown=obs_data.get("score_breakdown"),
            done=payload.get("done", False),
            reward=payload.get("reward"),
            metadata=payload.get("metadata", obs_data.get("metadata", {})),
        )
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
            metadata=payload.get("metadata"),
        )

    def _parse_state(self, payload: Dict) -> State:
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
