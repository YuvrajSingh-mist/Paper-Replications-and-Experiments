# TermDraw + Verifiers / PrimeRL (`single-turn-agentic-rl-primerl`)

Same TermDraw-Bench task + **exact GEval** reward as the OpenEnv/TRL branch, rewritten as a Verifiers **v1 taskset** for PrimeRL.

## What you write vs what the stack owns

| You own | Stack owns |
| --- | --- |
| Dataset staging + GEval reward (`environments/termdraw`) | Rollouts, GRPO, vLLM, weight sync |
| `configs/rl.toml` / `eval.toml` | Trainer / orchestrator / inference |

## Scoring (exact bench GEval)

1. Playwright-render candidate ASCII → PNG  
2. OpenAI multimodal judge → `structural_observations` + `semantics`  
3. Harness **structural** score (all-or-nothing)  
4. Judge **semantics_score**  
5. Bench `geval_score = structural + semantics` ∈ `[0, 2]`  
6. RL reward = `geval_score / 2` ∈ `[0, 1]`

Needs `OPENAI_API_KEY`, plus Node/Playwright under `environments/termdraw/termdraw/geval`.

## Setup (6GB NVIDIA laptop)

1. Install [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl) (their install script / `uv sync`).
2. Install this taskset into that environment:

```bash
cd /path/to/prime-rl
uv pip install -e /path/to/Post-Training/agentic-rl/environments/termdraw
```

3. GEval render deps:

```bash
cd /path/to/Post-Training/agentic-rl/environments/termdraw/termdraw/geval
npm install && npx playwright install chromium
export OPENAI_API_KEY=...
```

## Smoke eval (no trainer)

From the prime-rl venv (or any env with `verifiers` + this package):

```bash
uv run vf-eval termdraw -n 2 -r 1 -m gpt-4o-mini
# or
uv run eval @ /path/to/Post-Training/agentic-rl/configs/eval.toml
```

## RL on ~6GB VRAM

Config uses **SmolLM2-360M-Instruct + LoRA r=8**, short context, filesystem weight broadcast, and low vLLM util so one GPU can time-share.

```bash
cd /path/to/prime-rl
export OPENAI_API_KEY=...
uv run rl @ /path/to/Post-Training/agentic-rl/configs/rl.toml \
  --max-steps 5 \
  --run.name termdraw-smoke \
  --dry-run   # validate first

uv run rl @ /path/to/Post-Training/agentic-rl/configs/rl.toml \
  --max-steps 5 \
  --run.name termdraw-smoke
```

If OOM: lower `inference.vllm.gpu_memory_utilization`, `orchestrator.batch_size`, or `seq_len`.

## Layout

```
environments/termdraw/     # Verifiers taskset (id: termdraw)
  termdraw/taskset.py      # Single-turn Task + GEval @reward
  termdraw/geval/          # Bench-identical judge / render / schema
configs/rl.toml            # PrimeRL GRPO (6GB-oriented)
configs/eval.toml
```
