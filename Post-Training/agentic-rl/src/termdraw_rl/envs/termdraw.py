# TRL ``environment_factory`` wrapper over the OpenEnv TermDraw client.
"""Uses the ``openenv init`` package under ``envs/termdraw_env``."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_ENVS = Path(__file__).resolve().parents[3] / "envs"
if str(_ENVS) not in sys.path:
    sys.path.insert(0, str(_ENVS))

from termdraw_env import TermdrawAction, TermdrawEnv  # noqa: E402


def reward_from_env(environments, **kwargs) -> list[float]:
    """TRL reward_func: read structural score stored on each env instance."""
    return [float(getattr(env, "reward", 0.0) or 0.0) for env in environments]


def make_termdraw_factory(env_url: str, headers: dict[str, str] | None = None) -> type:
    """Return a no-arg TermDrawTrainEnv class for TRL ``environment_factory``."""

    class TermDrawTrainEnv:
        def __init__(self) -> None:
            self.client = TermdrawEnv(base_url=env_url, headers=headers).sync()
            self.reward = 0.0
            self.done = False
            self.task_id: str | None = None

        def reset(self, **kwargs: Any) -> str | None:
            self.client.close()
            self.client = TermdrawEnv(base_url=env_url, headers=headers).sync()

            assertions_json = kwargs.get("assertions_json")
            if assertions_json is None and kwargs.get("assertions") is not None:
                assertions_json = json.dumps(kwargs["assertions"])

            prompt = kwargs.get("task_prompt") or kwargs.get("raw_prompt") or ""
            if not prompt:
                chat = kwargs.get("prompt")
                if isinstance(chat, list):
                    for m in reversed(chat):
                        if isinstance(m, dict) and m.get("role") == "user":
                            prompt = m.get("content") or ""
                            break

            self.client.reset(
                prompt=prompt,
                task_prompt=kwargs.get("task_prompt") or prompt,
                assertions_json=assertions_json,
                task_id=kwargs.get("task_id"),
                category=kwargs.get("category"),
                task_dir=kwargs.get("task_dir"),
                vlm_judge_prompt=kwargs.get("vlm_judge_prompt"),
                reference_ascii=kwargs.get("reference_ascii"),
                reference_png_path=kwargs.get("reference_png_path"),
                source_ascii=kwargs.get("source_ascii"),
                source_png_path=kwargs.get("source_png_path"),
            )
            self.reward = 0.0
            self.done = False
            self.task_id = kwargs.get("task_id")
            # Dataset ``prompt`` already carries chat messages for the trainer.
            return None

        def submit(self, ascii_diagram: str) -> str:
            """
            Submit the final ASCII diagram for TermDraw scoring.

            Args:
                ascii_diagram: Plain-text ASCII diagram only (no markdown fences).

            Returns:
                Short status string with the structural reward.
            """
            if self.done:
                raise ValueError("Episode already finished. Call reset for a new task.")
            result = self.client.step(TermdrawAction(ascii_diagram=ascii_diagram))
            self.reward = float(result.reward or 0.0)
            self.done = True
            score = getattr(result.observation, "score", self.reward)
            return f"reward={self.reward:.3f} score={score}"

        def get_reward(self) -> float:
            return float(self.reward)

    return TermDrawTrainEnv
