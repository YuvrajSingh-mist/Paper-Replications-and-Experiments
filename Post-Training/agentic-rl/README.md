# Agentic RL — OpenEnv Wordle + TRL GRPO (MPS)

Libraries as shipped:

| Layer | Package / API |
| --- | --- |
| Env | `textarena_env.TextArenaEnv` / `TextArenaAction` |
| Dataset | `openenv/wordle-tool-calls-sft` |
| Trainers | `trl.SFTTrainer` → `trl.GRPOTrainer` + `environment_factory` |

Branch: `agentic-rl-wordle`.

## Why SFT before GRPO (not “broken libs”)

From the current OpenEnv / TRL recipe ([TRL #7932](https://github.com/huggingface/trl/pull/7932), [TRL Wordle README](https://github.com/huggingface/trl/tree/main/examples/grpo_wordle), OpenEnv `examples/wordle`):

1. **Base models almost never win** (Qwen3-1.7B: 0/30). Zero wins ⇒ every group gets the same reward ⇒ GRPO has nothing to learn. Our smoke saw `tools/call_frequency=0` for the same reason.
2. **SFT on solver games** teaches the `guess` tool format. Published data: [`openenv/wordle-tool-calls-sft`](https://huggingface.co/datasets/openenv/wordle-tool-calls-sft). Official SFT ckpt for Qwen: `openenv/Qwen3-1.7B-Wordle-SFT` (10/30 wins).
3. **Shaped rewards** (win speed + partial greens + invalid penalty), not raw env reward alone.
4. **New OpenEnv client per game** (TRL [#8129](https://github.com/huggingface/trl/pull/8129) / OpenEnv [#1560](https://github.com/openenv/OpenEnv/pull/1560)) — already in our `WordleEnv`.
5. **Space concurrency**: public `openenv/wordle` allows ~8 parallel sessions. Full TRL recipe duplicates the Space with `MAX_CONCURRENT_ENVS=96`. We keep `num_generations=4` so we stay under the public limit.

Echo’s earlier `openenv-core` install failure was a **stale package rename** (`openenv-core` → `openenv`), not the training loop being broken.

## Layout

```
configs/sft_wordle.yaml
configs/grpo_wordle.yaml
src/agentic_rl/prompts/     # task text (Wordle)
src/agentic_rl/envs/         # OpenEnv factory + rewards
src/agentic_rl/train_sft.py
src/agentic_rl/train_grpo.py # training only
templates/chatml_tools.jinja
scripts/train_sft.sh
scripts/train_grpo.sh
scripts/run_full.sh          # SFT → GRPO
```

## Full run (mini3)

```bash
cd ~/Data/agentic-rl
./setup.sh
tmux new -s wordle-full './scripts/run_full.sh 2>&1 | tee outputs/full-run/console.log'
```

Or stepwise:

```bash
./scripts/train_sft.sh
./scripts/train_grpo.sh --model outputs/sft-wordle-smollm2-360m/final
```

## MPS deltas vs the A100 recipe

- No vLLM; generate on-device
- LoRA, fp32, smaller gens/batch for 16 GB unified memory
- ChatML tools template (SmolLM2 stock template cannot render `tool_calls`)
