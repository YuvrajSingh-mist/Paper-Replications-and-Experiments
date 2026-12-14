# Single-turn TermDraw env (OpenEnv-shaped locally; no remote Space required).
"""
reset(task) → observation (prompt)
step(ascii_diagram) → reward from assertions, done=True

This matches the OpenEnv idea (reset/step/reward) for single-turn diagram
generation. A Verifiers-style taskset can call the same ``score_ascii`` reward.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from termdraw_rl.prompts.termdraw import build_user_prompt
from termdraw_rl.rewards.assertions import score_ascii


@dataclass
class StepResult:
    observation: str
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


class TermDrawEnv:
    """Local single-turn env over one TermDraw task dict."""

    def __init__(self) -> None:
        self.task: dict[str, Any] | None = None
        self.done = True

    def reset(self, task: dict[str, Any], **kwargs) -> str:
        self.task = task
        self.done = False
        return build_user_prompt(task)

    def step(self, ascii_diagram: str) -> StepResult:
        if self.task is None:
            raise RuntimeError("call reset(task) first")
        if self.done:
            raise RuntimeError("episode already done")
        scores = score_ascii(ascii_diagram, self.task["assertions"])
        self.done = True
        return StepResult(
            observation=ascii_diagram,
            reward=scores["reward"],
            done=True,
            info=scores,
        )


def make_termdraw_step_env():
    """
    Optional TRL ``environment_factory`` for a tool-style single step.

    Most TermDraw GRPO runs use ``reward_funcs`` directly (simpler single-turn).
    This factory exists if you want the model to call a ``submit`` tool once.
    """

    class TermDrawToolEnv:
        def __init__(self) -> None:
            self.env = TermDrawEnv()
            self.reward = 0.0
            self._task: dict[str, Any] | None = None

        def reset(self, **kwargs) -> str | None:
            # Dataset columns arrive as kwargs when using environment_factory.
            self.reward = 0.0
            task = {
                "prompt": kwargs.get("prompt") or "",
                "assertions": __import__("json").loads(kwargs["assertions_json"])
                if isinstance(kwargs.get("assertions_json"), str)
                else kwargs.get("assertions") or {},
            }
            if isinstance(task["prompt"], list):
                # chat prompt column
                task["prompt"] = task["prompt"][0]["content"]
            self._task = task
            return self.env.reset(task)

        def submit(self, ascii_diagram: str) -> str:
            """
            Submit the final ASCII diagram for scoring.

            Args:
                ascii_diagram: Plain-text ASCII diagram only (no markdown fences).

            Returns:
                Short status string with the structural reward.
            """
            result = self.env.step(ascii_diagram)
            self.reward = result.reward
            return f"reward={result.reward:.3f}"

    return TermDrawToolEnv
