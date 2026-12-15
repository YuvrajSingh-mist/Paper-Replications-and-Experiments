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
│   ├── queue_ft_kshot_optuna.sh · launch_ft_kshot_optuna_mini2.sh
│   ├── mini2_chain.sh       # Optuna → full-FT → lm_eval → Hub
│   ├── lora_kshot_chain.sh  # Optuna → LoRA SFT → lm_eval → Hub
│   ├── hub.sh · lib/hub/upload_arm.sh · organize_mathy_hub.sh
│   ├── sync_worklog.py · trackio_one_box.sh · sync_minis.sh
│   └── …
└── outputs/                 # gitignored: optuna · sft-* · lm_eval · handoff
```

**Hub (`YuvrajSingh9886/Mathy`) mirrors the same stage names:**

| Path | Contents |
| --- | --- |
| `sft/full-k{K}/` | Full-FT train logs + recipe + eval summary (`K` explicit, including `k0`) |
| `sft/lora-k{K}/` | LoRA train logs |
| `optuna/sft-full-k{K}/` | Full-FT Optuna trials |
| `optuna/sft-lora-k{K}/` | LoRA Optuna trials |
| `lm_eval/runs/…` | Post-train GSM8K eval trees |
| `trackio/` | Trackio DB exports + charts |

**Models (Trainer `final/` only):** [`mathy-sft`](https://huggingface.co/YuvrajSingh9886/mathy-sft) (k=0) · [`mathy-sft-k{K}`](https://huggingface.co/YuvrajSingh9886/mathy-sft-k3) · [`mathy-sft-lora`](https://huggingface.co/YuvrajSingh9886/mathy-sft-lora) · `mathy-sft-lora-k{K}`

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
3. **Full-data SFT** — `./run.sh sft` with a handoff YAML (see chains)  
4. **lm-eval** — `scripts/eval_gsm8k_ksweep_seeds.sh` (3 seeds)  
5. **Hub upload** — `scripts/lib/hub/upload_arm.sh` (model + `sft/*-k{K}/` + optuna + lm_eval + Trackio)  
6. **GRPO** — `./run.sh grpo` / `configs/grpo.yaml` (workers optional)

### Orchestration (multi-Mini)

| Script | Role |
| --- | --- |
| `scripts/queue_ft_kshot_optuna.sh` | Start full-FT Optuna for train-k=`K` |
| `scripts/mini2_chain.sh` | Wait `best.json` → write `sft_k{K}_train.yaml` → full-FT → eval → `upload_arm` |
| `scripts/lora_kshot_chain.sh` | Same for LoRA |
| `scripts/gemma_k0_chain.sh` | Gemma baselines → Optuna k=0 → full-FT → eval |
| `scripts/gemma_k1_chain.sh` | Gemma Optuna k=1 (fresh LR) → full-FT → eval → Hub |
| `scripts/gemma_lora_k3_chain.sh` | Gemma LoRA Optuna k=3 (fresh lr+r+α) → train → eval → Hub |
| `scripts/smollm_k0_chain.sh` | SmolLM2 Optuna k=0 → full-FT → eval → Hub |
| `scripts/sync_worklog.py scores` | Refresh WORKLOG score / tag tables after eval |
| `scripts/trackio_one_box.sh` | One Trackio server + mini2 DB merge |

---

## Results

Scores are GSM8K **test** (n=1319), tagged contract. Full detail + tag tables: [`WORKLOG.md`](./WORKLOG.md).

| Model | eval-k | strict | flex | proper tags |
| --- | ---: | ---: | ---: | ---: |
| Base Instruct | 0 | 0.000 | 0.082 | 0% |
| Base Instruct | 5 | 0.088±0.013 | 0.092±0.016 | ~93% |
| **Full-FT k=0** (`mathy-sft`) | 0 | **0.149** | **0.149** | **~97%** |
| **LoRA k=0** (`mathy-sft-lora`) | 0 | **0.172** | **0.173** | **~97%** |
| **Full-FT k=3** (`mathy-sft-k3`) | 3 | **0.166±0.002** | **0.166±0.002** | **~100%** |
| Full-FT k=1 | 1 | *in flight* | | |
| LoRA k=1 / k=3 | — | *queued / Optuna* | | |
| GRPO | — | *planned* | | |

**Read:** SFT raises strict vs base few-shot; LoRA k=0 currently leads full-FT k=0 on strict. Format tags are near-ceiling after SFT — do not confuse tag % with answer accuracy.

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

### 4. Full-FT path (Optuna → train → eval → Hub)

```bash
# HPO for train-k=3 (example)
K=3 FEWSHOT_SEED=7 MAX_LENGTH=2048 \
  bash scripts/queue_ft_kshot_optuna.sh

# Chain: best.json → full-data SFT → lm_eval @ EVAL_K → upload_arm
K=3 FEWSHOT_SEED=7 MAX_LENGTH=2048 EVAL_K=3 \
  bash scripts/mini2_chain.sh
```

Manual pieces if you prefer:

```bash
CONFIG=configs/sft_optuna.yaml ./run.sh sweep \
  --num-fewshot 3 --fewshot-seed 7 --max-length 2048 --no-packing \
  --study-name sft-gsm8k-full-k3-seed7 \
  --storage outputs/optuna/sft-full-k3.db \
  --output-root outputs/optuna/sft-full-k3

CONFIG=outputs/handoff/sft_k3_train.yaml ./run.sh sft   # after chain writes YAML
MODEL=outputs/sft-gsm8k-full-k3/final OUT_ROOT=outputs/lm_eval/mathy-sft-full-k3-gsm8k-k3-3seeds \
  KS=3 SEEDS='7 42 1234' ./scripts/eval_gsm8k_ksweep_seeds.sh

KIND=full K=3 EVAL_K=3 bash scripts/lib/hub/upload_arm.sh
```

### 5. LoRA path

```bash
CONFIG=configs/sft_optuna.yaml ./run.sh sweep --lora \
  --num-fewshot 0 --max-length 512 \
  --study-name sft-lora-k0 --storage outputs/optuna/sft-lora-k0.db \
  --output-root outputs/optuna/sft-lora-k0

# k-shot LoRA (after Optuna):
K=3 MAX_LENGTH=2048 EVAL_K=3 bash scripts/lora_kshot_chain.sh

# Gemma full-FT k=1 on mini3 — fresh Optuna (never reuses k=0 best.json)
WAIT_K0=1 STAGE=all bash scripts/gemma_k1_chain.sh
# or force a clean sweep: FORCE_FRESH_OPTUNA=1 STAGE=optuna bash scripts/gemma_k1_chain.sh

# Gemma LoRA k=3 on mini1 — fresh Optuna (never reuses other arms' best.json)
FORCE_FRESH_OPTUNA=1 STAGE=all bash scripts/gemma_lora_k3_chain.sh
# or upload only: KIND=lora K=0 bash scripts/lib/hub/upload_arm.sh
```

### 6. GRPO (planned)

```bash
./run.sh grpo              # configs/grpo.yaml — edit workers[] for your LAN
# optional rollout: ./run.sh serve-worker
```

### 7. Tracking + WORKLOG

```bash
bash scripts/trackio_one_box.sh          # dash :7860 + merge from mini2
uv run python scripts/sync_worklog.py scores
bash scripts/lib/hub/organize_mathy_hub.sh
```

Long jobs: use **tmux** (`tmux new -d -s sft './run.sh sft'`). Skip Trackio UI with `SKIP_TRACKIO_DASH=1`.

More ops detail: [`WORKLOG.md`](./WORKLOG.md) · HF layout mirror: [`YuvrajSingh9886/Mathy`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy).
