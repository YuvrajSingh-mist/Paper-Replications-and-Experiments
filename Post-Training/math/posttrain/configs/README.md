# Configs

**Rule:** edit fields in place. Ask before changing `max_length`. Do **not** fork YAML per experiment.

| File | Role |
| --- | --- |
| `sft.yaml` | SFT recipe — full-FT or LoRA (`lora.enabled`) |
| `sft_optuna.yaml` | Single Optuna entrypoint → `sft.yaml` |
| `grpo.yaml` / `eval.yaml` | GRPO + lm-eval |

## Optuna arms (same file, separate studies)

```bash
# Full-FT k-shot (active arms: k=2 and k=3)
CONFIG=configs/sft_optuna.yaml ./run.sh sweep --num-fewshot 2 --fewshot-seed 7 --auto-study-paths

# LoRA (enables peft + searches lr + r + alpha; own study db via --study-tag)
CONFIG=configs/sft_optuna.yaml ./run.sh sweep --lora --study-tag lora
```

rsync copies the whole tree; each Mini picks an arm with flags. GRPO: edit `grpo.yaml` only (no Optuna study).

Scripts: `./run.sh` · `hub.sh` · see `README.md` for copy-paste run commands.
