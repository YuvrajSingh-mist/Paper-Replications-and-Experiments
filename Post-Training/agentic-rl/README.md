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
5. `geval_score = structural + semantics` ∈ `[0, 2]` (RL reward uses this exact scale)

Needs `OPENAI_API_KEY`, plus Node/Playwright under `environments/termdraw/termdraw/geval`.

## Speedrun (one command)

Install [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl) once (`uv sync`). On a **single GPU**, apply the colocate patch so infer+train can share device 0:

```bash
cd /path/to/prime-rl
git apply /path/to/agentic-rl/patches/prime-rl-1gpu-colocate.patch
```

Then:

```bash
export OPENAI_API_KEY=...
export PRIME_RL_ROOT=/path/to/prime-rl   # or pass --prime-rl
cd Post-Training/agentic-rl
./speedrun.sh            # check tools, install taskset, npm/playwright, stage HF tasks, dry-run
./speedrun.sh --train    # same + 5 real RL steps
```

Flags: `--skip-npm`, `--skip-dry-run`, `--max-steps N`, `--run-name NAME`.

Config uses **SmolLM2-360M-Instruct + LoRA r=8**, `deployment` 1+1 colocated, vLLM util **0.28**, judge **gpt-5.4** (bench GEval contract; `gpt-4o-mini` often drops required schema fields). If OOM: lower `inference.vllm.gpu_memory_utilization`, `orchestrator.batch_size`, or `seq_len` in `configs/rl.toml`. If Triton/JIT needs a compiler, set `CC`/`CXX` in the environment (or `[inference.env_vars]` / `[env_vars]`).

## Layout

```
environments/termdraw/     # Verifiers taskset (id: termdraw)
  termdraw/taskset.py      # Single-turn Task + GEval @reward
  termdraw/geval/          # Bench-identical judge / render / schema
configs/rl.toml            # PrimeRL GRPO (6GB-oriented)
configs/eval.toml
patches/                   # optional prime-rl 1-GPU colocate patch
```
