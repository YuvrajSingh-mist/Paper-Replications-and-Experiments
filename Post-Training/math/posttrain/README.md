# Mathy — post-training (Mac Mini / Apple Silicon)

**Mathy** = SmolLM2-360M-Instruct post-trained on GSM8K with `<reasoning>` / `<answer>` tags.

TRL SFT → Optuna LR sweep → GRPO → lm-eval. Git branch `smollm-gsm8k`; Hub names are Mathy.

| Kind | Hub id |
| --- | --- |
| Artifacts dataset | [`YuvrajSingh9886/Mathy`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy) (`lm_eval/`, `optuna/`, …) |
| SFT checkpoint | `YuvrajSingh9886/mathy-sft` (after train) |
| GRPO checkpoint | `YuvrajSingh9886/mathy-grpo` (after train) |

## Requirements

- Apple Silicon macOS (MPS). Other hosts may work but are untested.
- `curl`. Trainer setup installs [uv](https://docs.astral.sh/uv/) if missing.
- Hugging Face login for gated models / artifact upload: `hf auth login`
- Optional: Trackio Space id in `configs/sft.yaml`; WandB for GRPO

All Python deps install into this repo’s `.venv` via `uv sync`. Nothing goes into system Python.

## Quick start

```bash
cd Post-Training/math/posttrain
./run.sh setup                 # creates .venv (uv); never uses system pip
./run.sh data                  # prefetch GSM8K, write outputs/data/gsm8k/manifest.json
./run.sh sft --max-steps 2     # smoke SFT
./run.sh eval --limit 8        # smoke lm-eval
```

GRPO rollout Macs (vllm-metal only):

```bash
./run.sh setup --worker
# edit configs/grpo.yaml workers[] (url / host / user) for your LAN
./run.sh serve-worker
```

Long jobs should run under tmux so they survive laptop sleep / Cursor exit:

```bash
tmux new-session -d -s sft './run.sh sft'
tmux new-session -d -s ksweep './run.sh eval-ksweep'
```

## `./run.sh` commands

| Command | What it runs |
| --- | --- |
| `setup [--train\|--worker\|--all]` | `setup.sh` → project `.venv` and/or vllm-metal |
| `data` | `scripts/prepare_data.sh` |
| `sft` | `scripts/train_sft.sh` |
| `sweep` | `scripts/sweep.sh` (Optuna; `CONFIG=` selects stage YAML) |
| `grpo` | `scripts/train_grpo.sh` |
| `eval [model] …` | `scripts/evals.sh` |
| `eval-split [model] …` | instruct suite, one process per task |
| `eval-ksweep` | GSM8K k=1..5 × few-shot seeds |
| `serve-worker` | vllm-metal LoRA server |
| `pipeline [--skip-sft\|--skip-grpo\|--skip-eval]` | data → sft → grpo → eval-split |

Pass-through flags go to the child script (`./run.sh sft --max-steps 2`, `./run.sh eval --limit 8`).

## Layout

```
run.sh / setup.sh
configs/           sft.yaml | sft_optuna.yaml | grpo.yaml | eval.yaml
src/data/          shared GSM8K builders + prepare
src/common/        train.log / metrics.jsonl helpers
src/sweep/         Optuna HPO (stage + search space from YAML)
src/sft/           SFT trainer
src/grpo/          GRPO trainer + rewards
src/grpo/workers/  remote rollouts + LoRA sync
src/eval/          lm-eval wrapper
scripts/           child shells called by run.sh
outputs/           gitignored runs (data/, sft-*, lm_eval/, optuna/, …)
```

## New experiment branch

```bash
git checkout -b <model>-<task>
# edit model_name / model: in configs/*.yaml
./run.sh setup
./run.sh data
```

## Tracking and artifacts

- SFT / Optuna: Trackio projects `mathy-sft` / `mathy-sft-optuna`. Each run also writes `train.log`, `metrics.jsonl`, `run_snapshot.json` under its output dir.
- View: `uv run trackio show --project mathy-sft`
- All Hub dumps → [`Mathy`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy): `lm_eval/`, `optuna/`. Push evals with `uv run eval-push --root outputs/lm_eval`.
- Full-data SFT: Optuna best LR in `configs/sft.yaml` (packing on, bs=2, 4 epochs + early stop, full GSM8K test each epoch) → push as **`mathy-sft`**.

## Notes

- Device placement for SFT is Trainer/Accelerate on a single MPS device (no `device_map`).
- Packing is **on** for full SFT; MPS bf16 **bs=2** is the durable lock with packing (bs=4 OOM’d mid-run on 16GB).
- `configs/grpo.yaml` `workers[]` are LAN-specific; change them on a new machine.
- Research log: [`WORKLOG.md`](./WORKLOG.md).
