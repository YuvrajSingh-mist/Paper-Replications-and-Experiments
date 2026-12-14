# TermDraw GEval helpers for non-environment_factory reward_funcs mode.
"""Prefer OpenEnv ``submit`` + GEval. This module exposes score helpers only."""

from __future__ import annotations

import sys
from pathlib import Path

_ENVS = Path(__file__).resolve().parents[3] / "envs"
if str(_ENVS) not in sys.path:
    sys.path.insert(0, str(_ENVS))

from termdraw_env.server.geval import (  # noqa: E402
    score_candidate_geval,
    structural_score_from_assertions,
)

__all__ = ["score_candidate_geval", "structural_score_from_assertions"]
