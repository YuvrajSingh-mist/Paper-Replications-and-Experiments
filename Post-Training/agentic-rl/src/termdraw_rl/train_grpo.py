# OpenEnv TermDraw + TRL GRPO (environment_factory, SmolLM2 tools template).

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import torch
import yaml
from peft import AutoPeftModelForCausalLM, LoraConfig
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from termdraw_rl.data.prepare import load_tasks, tasks_to_grpo_dataset
from termdraw_rl.envs.termdraw import make_termdraw_factory, reward_from_env


def _load_config(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f)


def _tokenizer_with_tools(model_name: str, root: Path) -> AutoTokenizer:
    """SmolLM2 stock chat format cannot render tool_calls; load tools ChatML."""
    tok = AutoTokenizer.from_pretrained(model_name)
    template_path = root / "templates" / "chatml_tools.jinja"
    tok.chat_template = template_path.read_text()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _wait_ready(url: str, timeout_s: float = 90.0) -> None:
    """Any HTTP response (including 404 on /) means uvicorn is up."""
    from urllib.error import HTTPError, URLError

    deadline = time.time() + timeout_s
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            with urlopen(url.rstrip("/") + "/", timeout=2) as resp:
                _ = resp.status
                return
        except HTTPError:
            return
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(0.5)
    raise RuntimeError(f"TermDraw OpenEnv not ready at {url}: {last_err}")


def _ensure_env_server(root: Path, env_url: str, auto_start: bool) -> subprocess.Popen | None:
    """Start local OpenEnv TermDraw server if auto_start and URL is localhost."""
    if not auto_start:
        return None
    hostport = env_url.replace("http://", "").replace("https://", "").split("/")[0]
    if not hostport.startswith("127.0.0.1") and not hostport.startswith("localhost"):
        return None
    try:
        with urlopen(env_url.rstrip("/") + "/", timeout=1):
            print(f"env already up: {env_url}")
            return None
    except Exception:
        pass

    port = int(hostport.split(":")[-1]) if ":" in hostport else 8000
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "envs") + os.pathsep + str(root / "src") + os.pathsep + env.get(
        "PYTHONPATH", ""
    )
    env_dir = root / "envs" / "termdraw_env"
    cmd = [
        "uv",
        "run",
        "--project",
        str(env_dir),
        "uvicorn",
        "server.app:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    log = root / "outputs" / "full-run" / "env_server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log_f = log.open("w")
    proc = subprocess.Popen(
        cmd,
        cwd=str(env_dir),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    print(f"started TermDraw OpenEnv pid={proc.pid} → {env_url} (log {log})")
    _wait_ready(env_url)
    return proc


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="OpenEnv TermDraw + TRL GRPO.")
    parser.add_argument("--config", default="configs/grpo.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--env-url", default=None)
    parser.add_argument("--no-auto-env", action="store_true")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    cfg = _load_config(cfg_path)

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    model_name = args.model or cfg["model_name"]
    model_path = Path(model_name)
    if not model_path.is_absolute() and (root / model_path).exists():
        model_name = str((root / model_path).resolve())
    elif model_path.exists():
        model_name = str(model_path.resolve())

    output_dir = Path(args.output_dir or cfg["output_dir"])
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = cfg.get("env") or {}
    env_url = args.env_url or env_cfg.get("url") or "http://127.0.0.1:8000"
    gval = cfg.get("geval") or {}
    if gval.get("provider"):
        os.environ["TERMDRAW_GEVAL_PROVIDER"] = str(gval["provider"])
    if gval.get("model"):
        os.environ["TERMDRAW_GEVAL_MODEL"] = str(gval["model"])
    if gval.get("num_judgments") is not None:
        os.environ["TERMDRAW_GEVAL_NUM_JUDGMENTS"] = str(gval["num_judgments"])
    auto_start = (not args.no_auto_env) and bool(env_cfg.get("auto_start", True))
    env_proc = _ensure_env_server(root, env_url, auto_start)

    g = cfg["grpo"]
    max_steps = args.max_steps if args.max_steps is not None else int(g.get("max_steps", 50))

    tasks = load_tasks(categories=cfg.get("categories"))
    repeats = max(4, (max_steps * int(g["per_device_train_batch_size"]) // max(len(tasks), 1)) + 1)
    ds = tasks_to_grpo_dataset(tasks, repeats=repeats)
    print(f"device={device}  model={model_name}  tasks={len(tasks)}  rows={len(ds)}  env={env_url}")

    is_adapter = (Path(model_name) / "adapter_config.json").is_file()
    peft_config = None
    model_obj: Any = model_name
    if is_adapter:
        model_obj = AutoPeftModelForCausalLM.from_pretrained(model_name)
    else:
        lora = cfg["lora"]
        peft_config = LoraConfig(
            r=int(lora["r"]),
            lora_alpha=int(lora["alpha"]),
            lora_dropout=float(lora["dropout"]),
            target_modules=list(lora["target_modules"]),
            bias="none",
            task_type="CAUSAL_LM",
        )

    train_args = GRPOConfig(
        output_dir=str(output_dir),
        seed=int(cfg.get("seed", 42)),
        use_vllm=False,
        report_to="none",
        logging_steps=int(g.get("logging_steps", 1)),
        save_steps=int(g.get("save_steps", 25)),
        max_steps=max_steps,
        learning_rate=float(g["learning_rate"]),
        num_generations=int(g["num_generations"]),
        per_device_train_batch_size=int(g["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(g["gradient_accumulation_steps"]),
        max_completion_length=int(g["max_completion_length"]),
        max_tool_calling_iterations=int(g.get("max_tool_calling_iterations", 4)),
        temperature=float(g.get("temperature", 0.9)),
        top_p=float(g.get("top_p", 0.95)),
        beta=float(g.get("beta", 0.0)),
        loss_type=g.get("loss_type", "grpo"),
        bf16=bool(g.get("bf16", False)),
        fp16=bool(g.get("fp16", False)),
        activation_checkpointing=bool(g.get("activation_checkpointing", True)),
        log_completions=bool(g.get("log_completions", True)),
        num_completions_to_print=int(g.get("num_completions_to_print", 1)),
        mask_truncated_completions=bool(g.get("mask_truncated_completions", True)),
        remove_unused_columns=False,
    )

    trainer_kwargs: dict[str, Any] = {
        "model": model_obj,
        "processing_class": _tokenizer_with_tools(model_name, root),
        "reward_funcs": reward_from_env,
        "train_dataset": ds,
        "args": train_args,
        "environment_factory": make_termdraw_factory(env_url),
    }
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config

    try:
        trainer = GRPOTrainer(**trainer_kwargs)
        if device == "mps":
            trainer.model.to("mps")
        trainer.train()
        trainer.save_model(str(output_dir / "final"))
        print(f"done → {output_dir / 'final'}")
    finally:
        if env_proc is not None and env_proc.poll() is None:
            env_proc.terminate()
            try:
                env_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                env_proc.kill()


if __name__ == "__main__":
    main()
