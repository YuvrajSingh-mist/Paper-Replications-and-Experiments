# SPDX-License-Identifier: BSD-3-Clause
"""
TermDraw Environment — OpenEnv contract + TermDraw-Bench GEval rewards.

Scaffolded with ``openenv init termdraw_env``.
Scoring matches the benchmark: Playwright PNG → DeepEval-style multimodal judge
→ harness structural score + judge semantics_score → geval_score = S + M.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import TermdrawAction, TermdrawObservation
    from .geval import score_candidate_geval
except ImportError:
    from models import TermdrawAction, TermdrawObservation
    from server.geval import score_candidate_geval


class TermdrawEnvironment(Environment):
    """Single-turn TermDraw episode scored with official GEval."""

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self) -> None:
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._prompt: str = ""
        self._task_dir: Optional[Path] = None
        self._tmpdir: Optional[tempfile.TemporaryDirectory] = None
        self._task_id: Optional[str] = None
        self._category: Optional[str] = None
        self._done: bool = True

    def _cleanup_tmpdir(self) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
        self._task_dir = None

    def _stage_task_dir(self, **kwargs: Any) -> Path:
        """Use provided task_dir, or materialize assets into a temp dir."""
        given = kwargs.get("task_dir")
        if given:
            path = Path(str(given))
            if not path.is_dir():
                raise FileNotFoundError(f"task_dir not found: {path}")
            return path

        # Materialize from kwargs / JSON payloads for remote clients.
        self._cleanup_tmpdir()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="termdraw-task-")
        root = Path(self._tmpdir.name)

        assertions = kwargs.get("assertions")
        if assertions is None and kwargs.get("assertions_json") is not None:
            raw = kwargs["assertions_json"]
            assertions = json.loads(raw) if isinstance(raw, str) else raw
        if assertions is None:
            raise ValueError("reset requires task_dir or assertions(_json)")
        (root / "assertions.json").write_text(json.dumps(assertions, indent=2) + "\n")

        prompt = kwargs.get("task_prompt") or kwargs.get("prompt") or ""
        if isinstance(prompt, list):
            user_bits = [
                m.get("content", "")
                for m in prompt
                if isinstance(m, dict) and m.get("role") == "user"
            ]
            prompt = user_bits[-1] if user_bits else ""
        (root / "prompt.txt").write_text(str(prompt).strip() + "\n")

        vlm = kwargs.get("vlm_judge_prompt")
        if not vlm:
            raise ValueError("reset requires task_dir or vlm_judge_prompt")
        (root / "vlm_judge_prompt.txt").write_text(str(vlm))

        ref_ascii = kwargs.get("reference_ascii")
        if ref_ascii is not None:
            (root / "reference.ascii").write_text(
                ref_ascii if str(ref_ascii).endswith("\n") else str(ref_ascii) + "\n"
            )

        ref_png = kwargs.get("reference_png_path") or kwargs.get("reference_png")
        if not ref_png:
            raise ValueError("reset requires task_dir or reference_png_path")
        shutil.copy2(str(ref_png), root / "reference.png")

        src_png = kwargs.get("source_png_path") or kwargs.get("source_png")
        if src_png and Path(str(src_png)).exists():
            shutil.copy2(str(src_png), root / "source.png")
        src_ascii = kwargs.get("source_ascii")
        if src_ascii:
            (root / "source.ascii").write_text(
                src_ascii if str(src_ascii).endswith("\n") else str(src_ascii) + "\n"
            )
        return root

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        prompt: Optional[str] = None,
        task_prompt: Optional[str] = None,
        assertions_json: Optional[str] = None,
        assertions: Optional[dict[str, Any]] = None,
        task_id: Optional[str] = None,
        category: Optional[str] = None,
        task_dir: Optional[str] = None,
        vlm_judge_prompt: Optional[str] = None,
        reference_ascii: Optional[str] = None,
        reference_png_path: Optional[str] = None,
        source_ascii: Optional[str] = None,
        source_png_path: Optional[str] = None,
        **kwargs: Any,
    ) -> TermdrawObservation:
        self._task_dir = self._stage_task_dir(
            task_dir=task_dir,
            prompt=prompt,
            task_prompt=task_prompt,
            assertions_json=assertions_json,
            assertions=assertions,
            vlm_judge_prompt=vlm_judge_prompt,
            reference_ascii=reference_ascii,
            reference_png_path=reference_png_path or kwargs.get("reference_png"),
            source_ascii=source_ascii,
            source_png_path=source_png_path or kwargs.get("source_png"),
        )

        if isinstance(prompt, list):
            user_bits = [
                m.get("content", "")
                for m in prompt
                if isinstance(m, dict) and m.get("role") == "user"
            ]
            self._prompt = user_bits[-1] if user_bits else ""
        else:
            text = task_prompt or prompt or ""
            if not text and (self._task_dir / "prompt.txt").exists():
                text = (self._task_dir / "prompt.txt").read_text()
            self._prompt = str(text).strip()

        self._task_id = task_id
        self._category = category
        self._done = False
        self._state = State(
            episode_id=episode_id if episode_id is not None else str(uuid4()),
            step_count=0,
        )
        return TermdrawObservation(
            prompt=self._prompt or "TermDraw environment ready — submit an ASCII diagram.",
            score=None,
            structural_score=None,
            semantics_score=None,
            task_id=self._task_id,
            category=self._category,
            score_breakdown=None,
            done=False,
            reward=0.0,
            metadata={"status": "ready", "seed": seed, "task_dir": str(self._task_dir)},
        )

    def step(self, action: TermdrawAction) -> TermdrawObservation:  # type: ignore[override]
        if self._done or self._task_dir is None:
            return TermdrawObservation(
                prompt=None,
                score=0.0,
                structural_score=0.0,
                semantics_score=0.0,
                task_id=self._task_id,
                category=self._category,
                done=True,
                reward=0.0,
                metadata={"error": "episode already done or not reset"},
            )

        scores = score_candidate_geval(self._task_dir, action.ascii_diagram)
        reward = float(scores["geval_score"])  # structural + semantics ∈ [0, 2]
        self._done = True
        self._state.step_count += 1
        return TermdrawObservation(
            prompt=None,
            score=reward,
            structural_score=float(scores["geval_structural_score"]),
            semantics_score=float(scores["geval_semantics_score"]),
            task_id=self._task_id,
            category=self._category,
            score_breakdown=scores,
            done=True,
            reward=reward,
            metadata={
                "status": "scored",
                "geval_provider": scores.get("geval_provider"),
                "geval_model": scores.get("geval_model"),
                "passed": scores.get("passed"),
            },
        )

    @property
    def state(self) -> State:
        return self._state
