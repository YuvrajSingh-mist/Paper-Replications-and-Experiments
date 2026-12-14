"""TermDraw OpenEnv client (EnvClient over HTTP / WebSocket)."""

from __future__ import annotations

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import TermDrawAction, TermDrawObservation


class TermDrawEnv(EnvClient[TermDrawAction, TermDrawObservation, State]):
    """Client for the TermDraw-Bench OpenEnv server."""

    def _step_payload(self, action: TermDrawAction) -> Dict:
        return {"ascii_diagram": action.ascii_diagram}

    def _parse_result(self, payload: Dict) -> StepResult[TermDrawObservation]:
        obs_data = payload.get("observation", {})
        observation = TermDrawObservation(
            prompt=obs_data.get("prompt"),
            score=obs_data.get("score"),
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
