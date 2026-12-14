# Re-export TermDraw structural scorer from the OpenEnv env package.
"""Training / rollouts import from here; logic lives in ``envs/termdraw_env``."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_ENVS = Path(__file__).resolve().parents[3] / "envs"
if str(_ENVS) not in sys.path:
    sys.path.insert(0, str(_ENVS))

from termdraw_env.server.scoring import score_ascii  # noqa: E402


def structural_reward(completions, assertions_json=None, **kwargs) -> list[float]:
    """TRL GRPO reward_func (reward_funcs mode, not environment_factory)."""
    rewards: list[float] = []
    if assertions_json is None:
        assertions_json = kwargs.get("assertions_json")
    if assertions_json is None:
        return [0.0] * len(completions)

    for i, completion in enumerate(completions):
        if isinstance(completion, list):
            text = completion[-1]["content"] if completion else ""
        else:
            text = str(completion)
        raw = assertions_json[i]
        assertions = json.loads(raw) if isinstance(raw, str) else raw
        rewards.append(score_ascii(text, assertions)["reward"])
    return rewards


__all__ = ["score_ascii", "structural_reward"]
