# Mathy — post-training (Mac Mini / Apple Silicon)

**Mathy** = SmolLM2-360M-Instruct post-trained on GSM8K with `<reasoning>` / `<answer>` tags.

TRL SFT → Optuna LR sweep → GRPO → lm-eval. Git branch `smollm-gsm8k`; Hub names are Mathy.

| Kind | Hub id |
| --- | --- |
| **Collection** | [`Mathy`](https://huggingface.co/collections/YuvrajSingh9886/mathy-6b1ffb436ee1c7bb16e4cfb1) — all models + dataset |
| Artifacts dataset | [`YuvrajSingh9886/Mathy`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy) (`lm_eval/`, `optuna/`, `sft/`, …) |
| **full-FT** k=0 | [`mathy-sft`](https://huggingface.co/YuvrajSingh9886/mathy-sft) — `final/` only |
| **full-FT** train-k=`K` | [`mathy-sft-k{K}`](https://huggingface.co/YuvrajSingh9886/mathy-sft-k3) e.g. `mathy-sft-k3` |
| **LoRA** SFT | [`mathy-sft-lora`](https://huggingface.co/YuvrajSingh9886/mathy-sft-lora) |
| GRPO | `mathy-grpo` / `mathy-grpo-lora` (planned) |

## Naming conventions

`K` = few-shot demos **in SFT train prompts**. `EVAL_K` = few-shot demos **at lm-eval**. Usually equal for k-shot arms.

**`full` / no `-lora` = full-parameter FT.** LoRA is always spelled `-lora`.

| Layer | Pattern | Notes |
| --- | --- | --- |
| Local train | `outputs/sft-gsm8k-full-k{K}/` | **full-FT**; `checkpoint-*` local; `final/` → Hub |
| Local eval | `outputs/lm_eval/mathy-sft-full-k{K}-gsm8k-k{EVAL_K}-3seeds/` | after full-FT |
| tmux train | `sft-full-k{K}` | full-FT |
| tmux eval | `eval-sft-full-k{K}-k{EVAL_K}` | first k = train-k, second = eval-k |
| HF **model** full-FT | `mathy-sft` / `mathy-sft-k{K}` | `final/` only |
| HF **model** LoRA | `mathy-sft-lora` | adapters |
| HF **dataset** | `Mathy/sft/full-k{K}/`, `Mathy/lm_eval/runs/…` | logs / eval / charts |

Full tables: [`WORKLOG.md` → Naming conventions](./WORKLOG.md#naming-conventions).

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
./run.sh sft --max-steps 2     # smoke SFT (also opens Trackio locally)
./run.sh eval --limit 8        # smoke lm-eval
```

`./run.sh sft` / `./run.sh sweep` start a **Trackio** dashboard in `tmux` if `:7860` is free (`http://127.0.0.1:7860/?project=…`). Open in Safari/Chrome. Skip with `SKIP_TRACKIO_DASH=1`.

**Repro:** YAML `seed: 42` → Trainer `seed` + `data_seed` + `PYTHONHASHSEED`. Optuna studies also use `study.seed: 42`.

GRPO rollout Macs (vllm-metal only):

```bash
./run.sh setup --worker
# edit configs/grpo.yaml workers[] (url / host / user) for your LAN
./run.sh serve-worker
```

Long jobs should run under tmux so they survive laptop sleep / Cursor exit:

```bash
# Full SFT: configs/sft.yaml has after_sft: true → Hub upload + LoRA Optuna on success
tmux new-session -d -s sft './run.sh sft'
# Backup handoff (log+final, not tmux death): tmux new-session -d -s sft-handoff './scripts/watch_after_sft.sh'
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
configs/                 sft.yaml | sft_lora*.yaml | *_optuna.yaml | grpo | eval
src/common/logging/      metrics.jsonl, run snapshots, Trackio env (import common.logging)
src/data/                GSM8K builders
src/sweep/               Optuna HPO
src/sft/ | src/grpo/ | src/eval/
scripts/                 train_sft / sweep / after_sft / evals …
outputs/                 gitignored runs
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
- Full-data SFT: Optuna best LR in `configs/sft.yaml` (packing on, bs=2, 4 epochs + early stop, full GSM8K test each epoch) → push as **`mathy-sft`**. On finish, `scripts/after_sft.sh` uploads then launches LoRA Optuna (`CONFIG=configs/sft_lora_optuna.yaml` — **lr + r + alpha**, 8 trials, same 2k subset recipe).

## Notes

- Device placement for SFT is Trainer/Accelerate on a single MPS device (no `device_map`).
- Packing is **on** for full SFT; MPS bf16 **bs=2** is the durable lock with packing (bs=4 OOM’d mid-run on 16GB).
- `configs/grpo.yaml` `workers[]` are LAN-specific; change them on a new machine.
- Research log: [`WORKLOG.md`](./WORKLOG.md).
