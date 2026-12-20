# Mathy

Post-train [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) on GSM8K with `<reasoning>` / `<answer>` tags (Apple Silicon / MPS).

| | |
| --- | --- |
| Git branch | `smollm-gsm8k` |
| This tree | `Post-Training/math/posttrain/` |
| HF collection | [Mathy](https://huggingface.co/collections/YuvrajSingh9886/mathy-6b1ffb436ee1c7bb16e4cfb1) |
| HF artifacts | [`YuvrajSingh9886/Mathy`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy) |
| Research log | [`WORKLOG.md`](./WORKLOG.md) |

## Table of contents

- [File structure](#file-structure)
- [Objective](#objective)
- [Methodology](#methodology)
- [Results](#results)
- [How you can reproduce these runs](#how-you-can-reproduce-these-runs)

---

## File structure

```text
Post-Training/math/posttrain/
├── setup.sh                 # bootstrap .venv (uv) / optional vllm-metal worker
├── run.sh                   # parent CLI: setup | data | sft | sweep | grpo | eval*
├── configs/
│   ├── sft.yaml             # full-data SFT (full-FT or LoRA via lora.enabled)
│   ├── sft_optuna.yaml      # Optuna HPO study
│   ├── grpo.yaml            # GRPO (planned / LAN workers)
│   └── eval.yaml            # lm-eval defaults
├── src/                     # sft · sweep · grpo · eval · data
├── scripts/
│   ├── prepare_data.sh
│   ├── train_sft.sh · train_grpo.sh · sweep.sh · evals.sh
│   ├── eval_gsm8k_ksweep_seeds.sh
│   ├── hub.sh · lib/hub/upload_arm.sh · organize_mathy_hub.sh
│   ├── serve_worker.sh · sync_worklog.py · trackio_one_box.sh
│   └── lib/                 # hub upload, eval tables, ensure_best_final
└── outputs/                 # gitignored: optuna · sft-* · lm_eval · handoff
```

**Hub (`YuvrajSingh9886/Mathy`) mirrors the same stage names:**

| Path | Contents |
| --- | --- |
| `sft/{smollm2,gemma}-full-k{K}/` | Full-FT train logs + recipe + eval summary (`K` explicit, including `k0`) |
| `sft/{smollm2,gemma}-lora-k{K}/` | LoRA train logs |
| `optuna/{smollm2,gemma}-sft-full-k{K}/` | Full-FT Optuna trials |
| `optuna/{smollm2,gemma}-sft-lora-k{K}/` | LoRA Optuna trials |
| `lm_eval/runs/…` | Post-train GSM8K eval trees |
| `trackio/` | Trackio DB exports + charts |

**Models (Trainer `final/` only):** [`mathy-smollm2-sft-k{K}`](https://huggingface.co/YuvrajSingh9886/mathy-smollm2-sft-k0) · [`mathy-smollm2-sft-lora-k{K}`](https://huggingface.co/YuvrajSingh9886/mathy-smollm2-sft-lora-k0) · [`mathy-gemma-sft-k{K}`](https://huggingface.co/YuvrajSingh9886/mathy-gemma-sft-k0) · [`mathy-gemma-sft-lora-k{K}`](https://huggingface.co/YuvrajSingh9886/mathy-gemma-sft-lora-k0)

---

## Objective

Teach a small instruct model to solve grade-school math **and** emit a fixed trace format:

```text
<reasoning>…</reasoning>
<answer>…</answer>
```

Measure both **answer correctness** (strict = number inside `<answer>`; flex = number anywhere) and **format compliance** (proper tags). Compare:

1. Base Instruct few-shot prompting  
2. Full-parameter SFT (full-FT) at train-k ∈ {0, 1, 3}  
3. LoRA SFT at the same k’s  
4. (Planned) GRPO full / LoRA on top of SFT

`K` = few-shot demos in the **train** prompt. `EVAL_K` = demos at **lm-eval** (matched for k-shot arms). Seeds: train demos `7`; eval mean±std over `{7, 42, 1234}`.

---

## Methodology

### Stack

- Base: SmolLM2-360M-Instruct  
- Train: TRL `SFTTrainer` on MPS (bf16), Trackio logging  
- HPO: Optuna (`./run.sh sweep`) on a fidelity subset, then full-data retrain with best params  
- Eval: custom GSM8K task (`src/eval/tasks/gsm8k.yaml`) — not stock `####`  
- Checkpointing: `eval_strategy`/`save_strategy` = `epoch`, `load_best_model_at_end` on **`eval_loss`** → Hub gets `final/` only  

### Stages

1. **Setup + data** — `./setup.sh` / `./run.sh setup`, then `./run.sh data`  
2. **Optuna** — LR (full-FT) or lr+r+α (LoRA); configs in `configs/sft_optuna.yaml`  
3. **Full-data SFT** — `./run.sh sft` with a handoff YAML (`configs/sft.yaml` + Optuna `best.json`)  
4. **lm-eval** — `scripts/eval_gsm8k_ksweep_seeds.sh` (3 seeds)  
5. **Hub upload** — `scripts/lib/hub/upload_arm.sh` (model + `sft/*-k{K}/` + optuna + lm_eval + Trackio)  
6. **GRPO** — `./run.sh grpo` / `configs/grpo.yaml` (workers optional)

After eval: `uv run python scripts/sync_worklog.py scores` refreshes [`WORKLOG.md`](./WORKLOG.md) tables.

---

## Results

GSM8K **test** (n=1319), strict = number in `<answer>`. Mean±std over eval seeds `{7,42,1234}`. Source of truth: [`WORKLOG.md`](./WORKLOG.md) (auto-synced blocks).

### SmolLM2-360M-Instruct

| Arm | train-k | eval-k | strict | flex |
| --- | ---: | ---: | ---: | ---: |
| Base (prompting) | — | 0 | 0.000 | 0.082 |
| Base (prompting) | — | 5 | 0.088±0.013 | 0.092±0.016 |
| Full-FT | 0 | 0 | 0.165±0.000 | 0.165±0.000 |
| Full-FT | 1 | 1 | 0.183±0.003 | 0.183±0.003 |
| LoRA | 0 | 0 | 0.183±0.000 | 0.183±0.000 |
| LoRA | 1 | 1 | 0.168±0.003 | 0.168±0.003 |
| LoRA | 3 | 3 | 0.171±0.002 | 0.171±0.002 |
| GRPO | — | — | planned | planned |

Round-1 k=0 full/LoRA @2048 also in WORKLOG (`mathy-sft`, `mathy-sft-lora`).

### Gemma-3-270m-it (local `model_name` on mini3)

| Arm | train-k | eval-k | strict | flex | Proper tags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base (prompting) | — | 0 | 0.000±0.000 | 0.068±0.000 | 0.0±0.0% |
| Base (prompting) | — | 1 | 0.000±0.000 | 0.098±0.003 | 0.0±0.0% |
| Base (prompting) | — | 3 | 0.003±0.001 | 0.079±0.005 | 2.1±0.5% |
| Base (prompting) | — | 5 | 0.004±0.000 | 0.068±0.007 | 4.1±0.5% |
| Full-FT | 0 | 0 | 0.066±0.000 | 0.067±0.000 | 84.1±0.0% |
| Full-FT | 1 | 1 | 0.106±0.006 | 0.107±0.006 | 98.6±0.4% |
| Full-FT | 3 | 3 | 0.098±0.002 | 0.098±0.002 | 99.6±0.2% |
| LoRA | 0 | 0 | 0.046±0.000 | 0.029±0.000 | 14.3±0.0% |
| LoRA | 1 | 1 | 0.111±0.002 | 0.066±0.002 | 85.5±0.6% |
| LoRA | 3 | 3 | 0.100±0.002 | 0.020±0.002 | 99.8±0.0% |

Gemma eval uses **bfloat16** on MPS (fp16 → NaN logits).

Artifacts: [`Mathy` dataset](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main) · Trackio projects `mathy-sft` / `mathy-sft-lora` / `*-optuna`.

---

## How you can reproduce these runs

### 0. Clone + enter

```bash
git clone https://github.com/YuvrajSingh-mist/Paper-Replications-and-Experiments.git
cd Paper-Replications-and-Experiments
git checkout smollm-gsm8k
cd Post-Training/math/posttrain
```

### 1. Environment

```bash
./setup.sh                 # or: ./run.sh setup
# GRPO rollout Mac only:
# ./setup.sh --worker
# ./setup.sh --all
```

Requires [uv](https://github.com/astral-sh/uv), Python 3.12+, Apple Silicon recommended. HF token if uploading: `huggingface-cli login`.

### 2. Data

```bash
./run.sh data              # prefetch GSM8K → outputs/data/gsm8k/
```

### 3. Smoke (optional)

```bash
./run.sh sft --max-steps 2
./run.sh eval --limit 8
```

### 4. Full-FT (SmolLM2) — Optuna → SFT → eval → Hub

Example **train-k=3**, **eval-k=3**, `max_length=2048`. Run each step in **tmux** on one machine.

```bash
export SKIP_LOGIN_CHECK=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

# 1) HPO (subset fidelity; writes outputs/optuna/sft-full-k3/best.json)
CONFIG=configs/sft_optuna.yaml ./run.sh sweep \
  --num-fewshot 3 --fewshot-seed 7 --max-length 2048 --no-packing \
  --study-name sft-gsm8k-lr-bs1-bf16-sub2k-k3-seed7 \
  --storage outputs/optuna/sft-full-k3.db \
  --output-root outputs/optuna/sft-full-k3

# 2) Handoff YAML: copy configs/sft.yaml → outputs/handoff/sft_k3_train.yaml and set:
#    data.num_fewshot=3, data.fewshot_seed=7, train.max_length=2048, train.packing=false,
#    train.learning_rate=<best_params.learning_rate from best.json>,
#    output_dir=outputs/sft-gsm8k-full-k3, hub_model_id=YuvrajSingh9886/mathy-sft-k3

CONFIG=outputs/handoff/sft_k3_train.yaml ./run.sh sft

# 3) GSM8K test × 3 seeds @ eval-k=3
MODEL=outputs/sft-gsm8k-full-k3/final \
OUT_ROOT=outputs/lm_eval/mathy-sft-full-k3-gsm8k-k3-3seeds \
KS=3 SEEDS='7 42 1234' DTYPE=float16 \
  ./scripts/eval_gsm8k_ksweep_seeds.sh

# 4) Hub + WORKLOG
KIND=full K=3 EVAL_K=3 FEWSHOT_SEED=7 \
SFT_OUT=outputs/sft-gsm8k-full-k3 \
EVAL_OUT=outputs/lm_eval/mathy-sft-full-k3-gsm8k-k3-3seeds \
  bash scripts/lib/hub/upload_arm.sh
uv run python scripts/sync_worklog.py scores
```

**k=0 @512** (SmolLM structure floor): same pattern with `--num-fewshot 0 --max-length 512` (packing on), `output_dir=outputs/sft-gsm8k-full-k0`, eval `KS=0`.

### 5. LoRA — Optuna → SFT → eval → Hub

```bash
# k=0 structure floor (@512)
CONFIG=configs/sft_optuna.yaml ./run.sh sweep --lora \
  --num-fewshot 0 --fewshot-seed 7 --max-length 512 \
  --study-name sft-lora-k0 --storage outputs/optuna/sft-lora-k0.db \
  --output-root outputs/optuna/sft-lora-k0

# Merge best.json into handoff YAML (lora.enabled true in configs/sft.yaml), then:
CONFIG=outputs/handoff/sft_lora_k0_train.yaml ./run.sh sft

MODEL=outputs/sft-lora-gsm8k-full-k0/final \
OUT_ROOT=outputs/lm_eval/mathy-sft-lora-gsm8k-k0-3seeds \
KS=0 SEEDS='7 42 1234' ./scripts/eval_gsm8k_ksweep_seeds.sh

KIND=lora K=0 EVAL_K=0 bash scripts/lib/hub/upload_arm.sh
```

**k-shot LoRA:** same as full-FT but `./run.sh sweep --lora` with matching `--num-fewshot` / `--max-length` / `--no-packing` when `max_length≥2048`.

### 6. Gemma-3-270m-it

Same commands; in the handoff YAML set `model_name` to your local checkout (e.g. `$HOME/models/gemma-3-270m-it`), `hub_model_id` to `mathy-gemma-sft*` / `mathy-gemma-sft-lora*`, tracking project `mathy-gemma-sft`, and use **`DTYPE=bfloat16`** on eval. Outputs follow `outputs/sft-gemma-*` / `outputs/lm_eval/mathy-gemma-*` (see WORKLOG per-arm tables).

### 7. GRPO (LoRA + vllm-metal on mini2 + mini3)

Edit **`configs/grpo.yaml` in place** (no per-run YAML forks). Default `workers[]`: **mini2** `10.10.0.2:8080`, **mini3** `10.10.0.3:8080`.

**Workers** (one tmux per Mac, after `./setup.sh --worker`):

```bash
# mini2
MODEL=$HOME/models/gemma-3-270m-it PORT=8080 \
ADAPTER_DIR=$HOME/grpo_adapters/gemma-lora-k0/grpo MAX_LORA_RANK=128 \
LORA_NAME=grpo ./scripts/serve_worker.sh

# mini3 — same; use another PORT if both on one host (here 8080 each on its machine)
```

**Gemma LoRA k=0** (SFT Optuna best: **lr `1.56964e-4`, r `8`, α `128`**; init from `outputs/sft-gemma-lora-gsm8k-full-k0/final`):

Set in `configs/grpo.yaml`: `model_name`, `lora_init_path`, `use_peft`/`use_remote_rollouts`, `lora.r`/`lora.alpha`, `grpo.learning_rate`, `output_dir`, `sync.local_adapter_dir`, tracking project.

**Trainer** (mini1, tmux):

```bash
export SKIP_LOGIN_CHECK=1 SKIP_TRACKIO_DASH=1
export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
cd Post-Training/math/posttrain
CONFIG=configs/grpo.yaml ./run.sh grpo --skip-passk
```

Rs sync the SFT `final/` adapter into each worker’s `ADAPTER_DIR` before train and after each `sync.every_steps` push from the trainer.

### 8. Tracking + WORKLOG

```bash
bash scripts/trackio_one_box.sh          # dash :7860 + merge from mini2
uv run python scripts/sync_worklog.py scores
bash scripts/lib/hub/organize_mathy_hub.sh
```

Long jobs: use **tmux** (`tmux new -d -s sft './run.sh sft'`). Skip Trackio UI with `SKIP_TRACKIO_DASH=1`.

More ops detail: [`WORKLOG.md`](./WORKLOG.md) · HF layout mirror: [`YuvrajSingh9886/Mathy`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy).
