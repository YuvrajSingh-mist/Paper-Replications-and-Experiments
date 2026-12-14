"""OpenEnv Environment: single-turn TermDraw ASCII scoring via assertions."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

# Allow importing termdraw_rl.rewards when served from this package tree.
_ROOT = Path(__file__).resolve().parents[3]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from termdraw_rl.rewards.assertions import score_ascii  # noqa: E402

try:
    from models import TermDrawAction, TermDrawObservation
except ImportError:
    from ..models import TermDrawAction, TermDrawObservation


class TermDrawEnvironment(Environment):
    """
    Single-turn TermDraw episode.

    reset(prompt=..., assertions_json=...) → observation with task prompt
    step(TermDrawAction(ascii_diagram=...)) → structural reward, done=True
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self) -> None:
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._prompt: str = ""
        self._assertions: dict[str, Any] = {}
        self._task_id: Optional[str] = None
        self._category: Optional[str] = None
        self._done: bool = True

    def reset(
        self,
        prompt: Optional[str] = None,
        assertions_json: Optional[str] = None,
        assertions: Optional[dict[str, Any]] = None,
        task_id: Optional[str] = None,
        category: Optional[str] = None,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> TermDrawObservation:
        if assertions is not None:
            self._assertions = dict(assertions)
        elif assertions_json is not None:
            raw = assertions_json
            self._assertions = json.loads(raw) if isinstance(raw, str) else dict(raw)
        else:
            self._assertions = {}

        # Dataset may pass chat-style prompt; keep a string for the observation.
        if isinstance(prompt, list):
            # Prefer last user message content.
            user_bits = [
                m.get("content", "")
                for m in prompt
                if isinstance(m, dict) and m.get("role") == "user"
            ]
            self._prompt = user_bits[-1] if user_bits else ""
        else:
            self._prompt = (prompt or "").strip()

        self._task_id = task_id
        self._category = category
        self._done = False
        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)

        return TermDrawObservation(
            prompt=self._prompt,
            score=None,
            task_id=self._task_id,
            category=self._category,
            score_breakdown=None,
            done=False,
            reward=0.0,
            metadata={"status": "ready"},
        )

    def step(self, action: TermDrawAction) -> TermDrawObservation:  # type: ignore[override]
        if self._done:
            return TermDrawObservation(
                prompt=None,
                score=0.0,
                task_id=self._task_id,
                category=self._category,
                done=True,
                reward=0.0,
                metadata={"error": "episode already done"},
            )

        scores = score_ascii(action.ascii_diagram, self._assertions)
        reward = float(scores["reward"])
        self._done = True
        self._state.step_count += 1
        return TermDrawObservation(
            prompt=None,
            score=reward,
            task_id=self._task_id,
            category=self._category,
            score_breakdown=scores,
            done=True,
            reward=reward,
            metadata={"status": "scored"},
        )

    @property
    def state(self) -> State:
        return self._state
