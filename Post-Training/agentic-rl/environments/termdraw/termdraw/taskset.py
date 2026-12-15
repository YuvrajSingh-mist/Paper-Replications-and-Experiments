"""TermDraw-Bench: single-turn ASCII diagrams scored with exact GEval.

Prompt in → one completion → Playwright PNG → OpenAI multimodal judge →
harness structural + semantics → reward = geval_score / 2 ∈ [0, 1].
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterator
from pathlib import Path

import verifiers.v1 as vf

from termdraw.data import load_tasks
from termdraw.geval import score_candidate_geval
from termdraw.parse import extract_ascii_diagram
from termdraw.prompts import SYSTEM_PROMPT, USER_PREFIX


class TermDrawData(vf.TaskData):
    task_dir: str
    category: str = ""
    difficulty: str = ""
    task_id: str = ""


class TermDrawTaskConfig(vf.TaskConfig):
    geval_provider: str = "openai"
    geval_model: str = "gpt-4o-mini"
    geval_num_judgments: int = 1


class TermDrawTask(vf.Task[TermDrawData, vf.State, TermDrawTaskConfig]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    async def finalize(self, trace: vf.Trace) -> None:
        ascii_diagram = extract_ascii_diagram(trace.last_reply or "")
        trace.info["ascii_diagram"] = ascii_diagram
        trace.info["task_dir"] = self.data.task_dir
        trace.info["category"] = self.data.category
        trace.info["difficulty"] = self.data.difficulty
        trace.info["task_id"] = self.data.task_id

    @vf.metric
    async def has_diagram(self, trace: vf.Trace) -> float:
        return float(bool((trace.info.get("ascii_diagram") or "").strip()))

    @vf.reward(weight=1.0)
    async def geval(self, trace: vf.Trace) -> float:
        ascii_diagram = str(trace.info.get("ascii_diagram") or "")
        if not ascii_diagram.strip():
            trace.info["geval_score"] = 0.0
            trace.info["geval_structural_score"] = 0.0
            trace.info["geval_semantics_score"] = 0.0
            return 0.0

        provider = self.config.geval_provider
        model = self.config.geval_model
        n_judge = self.config.geval_num_judgments
        task_dir = Path(self.data.task_dir)

        def _score() -> dict:
            return score_candidate_geval(
                task_dir,
                ascii_diagram,
                provider=provider,
                model=model,
                num_judgments=n_judge,
            )

        scores = await asyncio.to_thread(_score)
        # Bench geval_score ∈ [0, 2]; normalize to [0, 1] for RL.
        reward = float(scores["geval_score"]) / 2.0
        trace.info["geval_score"] = float(scores["geval_score"])
        trace.info["geval_structural_score"] = float(scores["geval_structural_score"])
        trace.info["geval_semantics_score"] = float(scores["geval_semantics_score"])
        trace.info["geval_model"] = scores.get("geval_model")
        trace.info["passed"] = scores.get("passed")
        return reward

    @vf.metric
    async def structural(self, trace: vf.Trace) -> float:
        return float(trace.info.get("geval_structural_score") or 0.0)

    @vf.metric
    async def semantics(self, trace: vf.Trace) -> float:
        return float(trace.info.get("geval_semantics_score") or 0.0)


class TermDrawConfig(vf.TasksetConfig):
    categories: list[str] | None = None
    stage_root: str = "outputs/tasks_cache"
    cache_dir: str | None = None
    task: TermDrawTaskConfig = TermDrawTaskConfig()


class TermDrawTaskset(vf.Taskset[TermDrawTask, TermDrawConfig]):
    def load(self) -> Iterator[TermDrawTask]:
        # Allow OPENAI_API_KEY / TERMDRAW_GEVAL_* to drive scoring without TOML churn.
        os.environ.setdefault("TERMDRAW_GEVAL_PROVIDER", self.config.task.geval_provider)
        os.environ.setdefault("TERMDRAW_GEVAL_MODEL", self.config.task.geval_model)

        rows = load_tasks(
            categories=self.config.categories,
            cache_dir=self.config.cache_dir,
            stage_root=self.config.stage_root,
        )
        for row in rows:
            yield TermDrawTask(
                TermDrawData(
                    prompt=USER_PREFIX + row["prompt"].strip() + "\n",
                    system_prompt=SYSTEM_PROMPT,
                    task_dir=row["task_dir"],
                    category=row["category"],
                    difficulty=row["difficulty"],
                    task_id=row["task_id"],
                ),
                self.config.task,
            )
