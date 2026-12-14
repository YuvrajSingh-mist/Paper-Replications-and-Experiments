# TermDraw OpenEnv + TRL GRPO (`single-turn-agentic-rl`)

Single-turn [TermDraw-Bench](https://yuvrajsingh-mist.github.io/ASCIITermDraw-Benchmark/) as a real **OpenEnv** environment, trained with **TRL** `GRPOTrainer` + `environment_factory` (same shape as Wordle / ReasoningGym).

| Piece | What we use |
| --- | --- |
| Data | [`YuvrajSingh9886/asciitermdraw-bench-public`](https://huggingface.co/datasets/YuvrajSingh9886/asciitermdraw-bench-public) (12 public tasks) |
| Env | OpenEnv package `envs/termdraw_env` (`reset` → prompt, `submit` tool → assertion reward) |
| Trainer | TRL `GRPOTrainer` + `environment_factory=TermDrawTrainEnv` |
| Model | `HuggingFaceTB/SmolLM2-360M-Instruct` (direct GRPO, no SFT) |
| Tools template | `templates/chatml_tools.jinja` (SmolLM2 cannot render tool calls otherwise) |

## Quick start

```bash
cd Post-Training/agentic-rl
./scripts/setup.sh
./scripts/train_grpo.sh --model HuggingFaceTB/SmolLM2-360M-Instruct
```

Serve the env alone: `./scripts/serve_env.sh`
