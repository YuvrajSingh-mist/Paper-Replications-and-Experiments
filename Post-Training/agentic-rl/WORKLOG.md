# Worklog — agentic-rl

## 2026-12-14 — Why it looked “broken”

| Source | Takeaway |
| --- | --- |
| [TRL #7932](https://github.com/huggingface/trl/pull/7932) | Wordle GRPO **must** start from SFT; base never wins ⇒ zero reward variance |
| [TRL `examples/grpo_wordle` README](https://github.com/huggingface/trl/tree/main/examples/grpo_wordle) | Solver data → SFT → GRPO; public Space concurrency ≈ 8; duplicate + `MAX_CONCURRENT_ENVS=96` for 64-game steps |
| [OpenEnv #1560](https://github.com/openenv/OpenEnv/pull/1560) / [TRL #8129](https://github.com/huggingface/trl/pull/8129) | New client per game (WebSocket drops on Spaces) |
| Echo `openenv-core` install fail | Rename to `openenv`; Wordle Space pins correctly |

## Full run on mini3 (`agentic-rl-wordle`)

Pipeline (libs as-is): `openenv/wordle-tool-calls-sft` → LoRA SFT on SmolLM2-360M → GRPO 50 steps vs `openenv-wordle.hf.space`.

| Stage | Result |
| --- | --- |
| SFT | 125 steps / 1 epoch on 1k games → `outputs/sft-wordle-smollm2-360m/final` |
| GRPO | 50/50 steps (~20 min) → `outputs/grpo-wordle-smollm2-360m/final` |
| `tools/call_frequency` | max **0.25**, nonzero on **2/50** steps |
| wins | **0** |

Stack ran end-to-end with official `textarena_env` + TRL. Learning signal stayed weak: **1 epoch LoRA on 360M is not enough** to lock the `guess` tool format the way the official Qwen3-1.7B full SFT does (10/30 wins before GRPO).

### Next knobs (still recipe-faithful)

1. More SFT (2–3 epochs) and/or higher LR / larger LoRA rank before GRPO  
2. Confirm SFT generations emit `<tool_call>…guess…` (eval script from OpenEnv `examples/wordle/evaluate.py`)  
3. Duplicate Wordle Space + raise concurrency if scaling gens past 4–8  
