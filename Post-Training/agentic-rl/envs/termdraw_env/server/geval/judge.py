# SPDX-License-Identifier: BSD-3-Clause
"""One-episode TermDraw GEval: render candidate → multimodal judge → scores."""

from __future__ import annotations

import os
import statistics
import tempfile
from pathlib import Path
from typing import Any

from .clients import (
    create_judge_client,
    encode_anthropic_image_block,
    encode_openai_image_data_url,
)
from .render import render_ascii_to_png
from .schema import (
    SYSTEM_PROMPT,
    semantics_score_from_observations,
    structural_score_from_observations,
)

_GEVAL_DIR = Path(__file__).resolve().parent
EVAL_MARKER = "Evaluate this task with the same rubric used for every benchmark task."


def load_shared_judge_contract() -> str:
    return (_GEVAL_DIR / "contract.txt").read_text().strip()


def build_judge_prompt(task_dir: Path) -> str:
    """Fill vlm_judge_prompt.txt and append the shared contract (bench-identical)."""
    prompt = (task_dir / "vlm_judge_prompt.txt").read_text().replace(
        "{model_output}",
        "[not included as text — see the attached candidate diagram image]",
    )
    return f"{prompt}\n\n{load_shared_judge_contract()}"


def _split_prompt_around_images(prompt: str) -> tuple[str, str]:
    if EVAL_MARKER not in prompt:
        raise RuntimeError(f"Expected marker not found in judge prompt: {EVAL_MARKER!r}")
    before, _, after = prompt.partition(EVAL_MARKER)
    return before.rstrip(), EVAL_MARKER + after


def build_user_content(provider: str, task_dir: Path, prompt: str, candidate_png: Path) -> Any:
    """Multimodal user message — same image order as TermDraw-Bench."""
    is_editing = (task_dir / "source.ascii").exists() or (task_dir / "source.png").exists()
    before, after = _split_prompt_around_images(prompt)

    if is_editing:
        image_order_note = (
            "You will receive three images in this exact order: Image 1 is the original "
            "diagram (the baseline before the edit), Image 2 is the candidate diagram (the "
            "model's output to judge), and Image 3 is the reference diagram (what the correct "
            "result should look like). Treating Image 1 as the original, compare Image 3 "
            "against Image 2 to check whether the requested edit produced the correct result, "
            "and use Image 1 to check that everything outside the edit was preserved."
        )
    else:
        image_order_note = (
            "You will receive two images in this exact order: Image 1 is the reference diagram "
            "(what the correct result should look like), and Image 2 is the candidate diagram "
            "(the model's output to judge)."
        )

    if provider == "openai":
        blocks: list[dict[str, Any]] = [
            {"type": "input_text", "text": before},
            {"type": "input_text", "text": image_order_note},
        ]
        if is_editing:
            blocks.append({"type": "input_text", "text": "Source diagram (the baseline before the edit):"})
            blocks.append(
                {
                    "type": "input_image",
                    "image_url": encode_openai_image_data_url(task_dir / "source.png"),
                }
            )
        blocks.append({"type": "input_text", "text": "Candidate diagram (the model's output to judge):"})
        blocks.append({"type": "input_image", "image_url": encode_openai_image_data_url(candidate_png)})
        blocks.append(
            {"type": "input_text", "text": "Reference diagram (what the correct result should look like):"}
        )
        blocks.append(
            {
                "type": "input_image",
                "image_url": encode_openai_image_data_url(task_dir / "reference.png"),
            }
        )
        blocks.append({"type": "input_text", "text": after})
        return [{"role": "user", "content": blocks}]

    if provider == "anthropic":
        content: list[dict[str, Any]] = [
            {"type": "text", "text": before},
            {"type": "text", "text": image_order_note},
        ]
        if is_editing:
            content.append({"type": "text", "text": "Source diagram (the baseline before the edit):"})
            content.append(encode_anthropic_image_block(task_dir / "source.png"))
        content.append({"type": "text", "text": "Candidate diagram (the model's output to judge):"})
        content.append(encode_anthropic_image_block(candidate_png))
        content.append({"type": "text", "text": "Reference diagram (what the correct result should look like):"})
        content.append(encode_anthropic_image_block(task_dir / "reference.png"))
        content.append({"type": "text", "text": after})
        return content

    raise ValueError(f"Unsupported provider: {provider}")


def score_candidate_geval(
    task_dir: Path,
    ascii_diagram: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    num_judgments: int | None = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    """
    Full TermDraw-Bench GEval for one candidate.

    Returns geval_score = structural + semantics (range [0, 2]), plus components.
    """
    provider = (provider or os.environ.get("TERMDRAW_GEVAL_PROVIDER") or "openai").lower()
    if provider == "openai":
        default_model = "gpt-5.4"
    else:
        default_model = "claude-sonnet-5"
    model = model or os.environ.get("TERMDRAW_GEVAL_MODEL") or default_model
    num_judgments = int(
        num_judgments
        if num_judgments is not None
        else os.environ.get("TERMDRAW_GEVAL_NUM_JUDGMENTS", "1")
    )

    task_dir = Path(task_dir)
    for required in ("assertions.json", "reference.png", "vlm_judge_prompt.txt"):
        if not (task_dir / required).exists():
            raise FileNotFoundError(f"Task dir missing {required}: {task_dir}")

    with tempfile.TemporaryDirectory(prefix="termdraw-geval-") as tmp:
        tmp_path = Path(tmp)
        ascii_path = tmp_path / "candidate.ascii"
        png_path = tmp_path / "candidate.png"
        ascii_path.write_text(ascii_diagram if ascii_diagram.endswith("\n") else ascii_diagram + "\n")
        render_ascii_to_png(ascii_path, png_path)

        prompt = build_judge_prompt(task_dir)
        user_content = build_user_content(provider, task_dir, prompt, png_path)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        client = create_judge_client(provider)

        structural_scores: list[float] = []
        semantics_scores: list[float] = []
        last_reason = ""
        structural_components: dict[str, float] = {}
        semantics_components: dict[str, Any] = {}

        for _ in range(max(1, num_judgments)):
            call = client.create(model=model, messages=messages, max_retries=max_retries)
            last_reason = call.result.reason
            s_score, structural_components = structural_score_from_observations(
                task_dir, call.result.structural_observations
            )
            m_score, semantics_components = semantics_score_from_observations(call.result.semantics)
            structural_scores.append(s_score)
            semantics_scores.append(m_score)

        mean_structural = statistics.mean(structural_scores)
        mean_semantics = statistics.mean(semantics_scores)
        geval_score = mean_structural + mean_semantics
        return {
            "reward": float(geval_score),
            "geval_score": float(geval_score),
            "geval_structural_score": float(mean_structural),
            "geval_semantics_score": float(mean_semantics),
            "geval_structural_stdev": float(statistics.pstdev(structural_scores)) if len(structural_scores) > 1 else 0.0,
            "geval_semantics_stdev": float(statistics.pstdev(semantics_scores)) if len(semantics_scores) > 1 else 0.0,
            "geval_provider": provider,
            "geval_model": model,
            "geval_num_judgments": num_judgments,
            "geval_reason": last_reason,
            "structural_components": structural_components,
            "semantics_components": semantics_components,
            "passed": mean_structural >= 0.9999 and mean_semantics >= 0.9999,
        }
