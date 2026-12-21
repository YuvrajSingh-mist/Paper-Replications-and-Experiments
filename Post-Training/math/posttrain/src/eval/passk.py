#!/usr/bin/env python3
"""GSM8K pass@k / pass^k runner using ``inspect_ai`` native ``pass_at`` and ``pass_k`` reducers."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
from inspect_ai import Epochs, Task, eval as inspect_eval
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer
from inspect_ai.solver import TaskState, generate, system_message

from common.helpers import PROJECT_ROOT, load_config, resolve_path
from grpo.rewards import score_answer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("eval.passk")

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "eval.yaml"
GSM8K_SYSTEM_PROMPT = (
    "You are an assistant expert at solving math problems. "
    "Preceding user/assistant turns (if any) are few-shot examples — match their "
    "format and style. Think step by step inside <reasoning>...</reasoning>, then put "
    "the final numeric answer inside <answer>...</answer>."
)


def _gold_number(ans: str) -> str:
    if "####" in ans:
        return ans.split("####")[-1].strip().replace(",", "")
    m = re.search(r"(-?[$0-9.,]{1,})", ans.replace(",", ""))
    return m.group(1) if m else ans.strip()


def _record_to_sample(record: dict[str, Any]) -> Sample:
    return Sample(input=str(record["question"]), target=_gold_number(str(record["answer"])))


@scorer(metrics=[accuracy()])
def _math_verify_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        text = state.output.completion or ""
        val = score_answer(text, target.text)
        ok = bool(val is not None and val >= 0.5)
        return Score(value=CORRECT if ok else INCORRECT, answer=text, explanation=f"gold={target.text}")

    return score


def _default_device_dtype() -> tuple[str, str]:
    if torch.backends.mps.is_available():
        return "mps", "float16"
    if torch.cuda.is_available():
        return "cuda", "bfloat16"
    return "cpu", "float32"


@contextmanager
def _resolve_inspect_model(model: str, *, device: str, dtype: str) -> Iterator[tuple[str, dict[str, Any]]]:
    if model.startswith(("mockllm/", "hf/", "openai/", "openai-api/", "vllm/")):
        yield model, {}
        return
    p = Path(model)
    cfg_p = p / "adapter_config.json"
    if p.is_dir() and cfg_p.is_file():
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base_name = json.loads(cfg_p.read_text())["base_model_name_or_path"]
        td = tempfile.TemporaryDirectory(prefix="inspect_merged_")
        try:
            merged_dir = Path(td.name)
            base_model = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=getattr(torch, dtype, torch.float16), trust_remote_code=True)
            merged = PeftModel.from_pretrained(base_model, str(p)).merge_and_unload()
            merged.save_pretrained(str(merged_dir))
            AutoTokenizer.from_pretrained(base_name, trust_remote_code=True).save_pretrained(str(merged_dir))
            yield f"hf/{base_name}", {"model_path": str(merged_dir), "device": device, "dtype": dtype, "trust_remote_code": True}
        finally:
            td.cleanup()
        return
    if p.is_dir():
        yield f"hf/{p.name}", {"model_path": str(p.resolve()), "device": device, "dtype": dtype, "trust_remote_code": True}
        return
    yield f"hf/{model}", {"device": device, "dtype": dtype, "trust_remote_code": True}


def _extract_metrics(eval_log: Any, k: int) -> dict[str, float | None]:
    by_reducer: dict[str, float] = {}
    for eval_score in (getattr(getattr(eval_log, "results", None), "scores", None) or []):
        reducer = getattr(eval_score, "reducer", None) or "mean"
        for mname, mobj in (getattr(eval_score, "metrics", None) or {}).items():
            if mname == "accuracy" and getattr(mobj, "value", None) is not None:
                by_reducer[reducer] = float(mobj.value)
    return {
        "correct_rate": by_reducer.get("mean"),
        "pass@1": by_reducer.get("pass_at_1"),
        "pass@k": by_reducer.get(f"pass_at_{k}"),
        "pass^k": by_reducer.get(f"pass_k_{k}"),
    }


def run_passk_inspect(*, model: str, eval_cfg: dict[str, Any], output_path: Path, limit: int | None = None) -> dict[str, Any]:
    """Run GSM8K pass@k / pass^k with ``inspect_ai`` built-in reducers."""
    pk = eval_cfg.get("passk") or {}
    k = int(pk.get("k", 4))
    temp, top_p = float(pk.get("temperature", 0.7)), float(pk.get("top_p", 0.95))
    max_gen = int(pk.get("max_new_tokens") or eval_cfg.get("max_gen_toks") or 512)
    limit = int(pk["max_problems"]) if (limit is None and pk.get("max_problems") is not None) else limit
    def_dev, def_dt = _default_device_dtype()
    device, dtype = str(eval_cfg.get("device") or def_dev), str(eval_cfg.get("dtype") or def_dt)
    output_path.mkdir(parents=True, exist_ok=True)

    dataset = hf_dataset(
        path=str(pk.get("dataset_name") or "openai/gsm8k"),
        name=str(pk.get("subset") or "main"),
        split=str(pk.get("split") or "test"),
        sample_fields=_record_to_sample,
        limit=limit,
    )
    reducers = ["mean", "pass_at_1"] + ([f"pass_at_{k}", f"pass_k_{k}"] if k > 1 else ["pass_k_1"])
    task = Task(
        name=f"gsm8k_passk_k{k}",
        dataset=dataset,
        solver=[system_message(GSM8K_SYSTEM_PROMPT), generate()],
        scorer=_math_verify_scorer(),
        epochs=Epochs(k, reducer=reducers),
    )
    with _resolve_inspect_model(model, device=device, dtype=dtype) as (inspect_model, model_args):
        logs = inspect_eval(
            task,
            model=inspect_model,
            model_args=model_args,
            log_dir=str(output_path),
            generate_config=GenerateConfig(temperature=temp, top_p=top_p, max_tokens=max_gen),
            max_connections=int(eval_cfg.get("batch_size") or 8),
            display="none",
        )
    metrics = _extract_metrics(logs[0], k) if logs else {"correct_rate": None, "pass@1": None, "pass@k": None, "pass^k": None}
    return {
        "backend": "inspect_ai", "model": model, "k": k, "temperature": temp, "top_p": top_p,
        "max_gen_toks": max_gen, "limit": limit, "device": device, "dtype": dtype,
        **metrics,
        "log_file": str(getattr(logs[0], "location", "")) if logs else "",
    }


def evaluate_passk(
    *, model_name_or_path: str, dataset=None, k: int = 4, n_samples: int | None = None,
    max_new_tokens: int = 512, temperature: float = 0.7, top_p: float = 0.95,
    max_problems: int | None = None, seed: int = 42,
    eval_config: str | Path | None = None, output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Entry hook called by ``grpo.helpers.train_setup.run_final_passk_eval``."""
    _ = dataset, n_samples, seed
    cfg = load_config(resolve_path(eval_config) if eval_config else DEFAULT_CONFIG)
    cfg.setdefault("passk", {}).update({"k": k, "temperature": temperature, "top_p": top_p, "max_new_tokens": max_new_tokens, "max_problems": max_problems})
    out = resolve_path(output_path) if output_path else resolve_path((cfg["passk"]).get("output_path") or "outputs/lm_eval/passk")
    return run_passk_inspect(model=model_name_or_path, eval_cfg=cfg, output_path=out, limit=max_problems)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--max-problems", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    pk = dict(cfg.get("passk") or {})
    for key in ("k", "temperature", "top_p", "max_new_tokens", "max_problems"):
        val = getattr(args, key)
        if val is not None:
            pk[key] = val
    cfg["passk"] = pk
    out = resolve_path(args.out) if args.out else resolve_path(pk.get("output_path") or "outputs/lm_eval/passk")
    summary = run_passk_inspect(model=args.model or str(cfg.get("model") or "HuggingFaceTB/SmolLM2-360M-Instruct"), eval_cfg=cfg, output_path=out, limit=pk.get("max_problems"))
    (out / "passk_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    logger.info("inspect_ai pass@1=%.4f pass@%s=%.4f pass^%s=%.4f → %s", float(summary.get("pass@1") or 0), pk.get("k", 4), float(summary.get("pass@k") or 0), pk.get("k", 4), float(summary.get("pass^k") or 0), out / "passk_summary.json")


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    main()
