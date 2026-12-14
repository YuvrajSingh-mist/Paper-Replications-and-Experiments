# TermDraw OpenEnv + TRL GRPO (`single-turn-agentic-rl`)

[TermDraw-Bench](https://yuvrajsingh-mist.github.io/ASCIITermDraw-Benchmark/) as an OpenEnv environment + TRL `GRPOTrainer` (`environment_factory`).

## OpenEnv env (canonical)

Scaffolded with the official CLI, then customized:

```bash
openenv init termdraw_env
# → envs/termdraw_env/  (models, client, server, openenv.yaml, validation, Dockerfile)
```

| Local (required for train) | Deploy (optional) |
| --- | --- |
| `cd envs/termdraw_env && uv run --project . server` | `openenv push` / `openenv build` |

## Train (TRL)

```bash
./scripts/setup.sh
./scripts/train_grpo.sh --model HuggingFaceTB/SmolLM2-360M-Instruct
```

`prompts/messages.py` holds chat/system text for the trainer (not the OpenEnv package).
