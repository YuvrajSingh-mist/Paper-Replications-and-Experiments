# Worklog: Mathy (GSM8K post-training on Mac Minis)

> Living notes for a [style of write-up like Anshuman’s GSM8K worklog](https://heyyanshuman.com/posts/posttraining_gsm8k_worklog/).  
> Keep this file updated as we go; later we can turn sections into tables/figures for a public post.

**Project name:** **Mathy** — cute Hub brand for this SmolLM2 → GSM8K line.  
**Baseline (active):** `HuggingFaceTB/SmolLM2-360M-Instruct` → checkpoints **`mathy-sft`** / **`mathy-grpo`**.  
**Second model (locked, next line):** `google/gemma-3-270m-it` — ~270M, no official GRPO; same SFT→GRPO story after SmolLM2 arms finish.  
**Artifacts dataset (one):** [`YuvrajSingh9886/Mathy`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy) (`lm_eval/`, `optuna/`, …).  
**HF collection (all Mathy repos):** [`YuvrajSingh9886/Mathy`](https://huggingface.co/collections/YuvrajSingh9886/mathy-6b1ffb436ee1c7bb16e4cfb1)  
**Task:** GSM8K with `<reasoning>` / `<answer>` tags.  
**Hardware:** Apple Silicon Mac Minis — trainer on MPS; GRPO rollouts via **vllm-metal**.  
**Code root:** `Post-Training/math/posttrain/` · branch `smollm-gsm8k`  
**Tracking:** Trackio `mathy-sft` / `mathy-sft-optuna` · Space `YuvrajSingh9886/mathy-trackio`

**Machine roles (2026-12-13)**

| Host | Role |
| --- | --- |
| **mini1** (this machine / “Mini M”) | **Central:** WORKLOG + git + primary training (LoRA@512 in flight). Pulls results from mini2 into WORKLOG. |
| **mini2** | **Experiment runner:** Optuna / delegated full-FT. Not the source of truth for docs — results get written back to mini1 WORKLOG. |

---

## Naming conventions

`K` = few-shot demos **in the SFT train prompt**. `EVAL_K` = few-shot demos **at lm-eval time**. They are independent (usually equal for the k-shot FT arms).

**full-FT vs LoRA:** anything with `full` in the local/tmux/dataset path (or model id `mathy-sft` / `mathy-sft-k{K}` **without** `-lora`) is **full-parameter fine-tune**. LoRA is always explicit: `mathy-sft-lora`, `sft/lora/`, `sft-lora-*`.

### Local paths

| Pattern | Meaning |
| --- | --- |
| `outputs/sft-gsm8k-full-k{K}/` | **full-FT** run for train-k=`K` (`full` = all weights) |
| `…/checkpoint-{step}` | Mid-run ckpt (**local only** — not uploaded to Hub) |
| `…/final/` | Best / end weights written by Trainer → what we push to the model repo |
| `outputs/optuna/sft-gsm8k-lr-k{K}/` | Optuna LR study for that train-k (full-FT search) |
| `outputs/lm_eval/mathy-sft-full-k{K}-gsm8k-k{EVAL_K}-3seeds/` | Post–full-FT GSM8K sweep (seeds 7/42/1234) |

### tmux session names

| Pattern | Meaning |
| --- | --- |
| `sft-optuna-k{K}` | Optuna sweep (full-FT HPs) |
| `sft-full-k{K}` | **full-FT** train |
| `eval-sft-full-k{K}-k{EVAL_K}` | lm-eval after that **full-FT** — **first** `k` = train-k, **second** = eval-k (e.g. `eval-sft-full-k3-k3`) |

### Hugging Face — **models** (weights)

Only `final/` is pushed (best checkpoint). Mid-run `checkpoint-*` stay on disk.

| Repo | Kind | What |
| --- | --- | --- |
| [`mathy-sft`](https://huggingface.co/YuvrajSingh9886/mathy-sft) | **full-FT** | Round-1 **k=0** |
| [`mathy-sft-k{K}`](https://huggingface.co/YuvrajSingh9886/mathy-sft-k3) | **full-FT** | train-k=`K` (e.g. `mathy-sft-k3`, `mathy-sft-k1`) |
| [`mathy-sft-lora`](https://huggingface.co/YuvrajSingh9886/mathy-sft-lora) | **LoRA** | adapter SFT (not full-FT) |
| `mathy-grpo` / `mathy-grpo-lora` | planned | full-FT / LoRA GRPO |

Collection notes on Hub also say **full-FT** vs **LoRA** explicitly: [`Mathy` collection](https://huggingface.co/collections/YuvrajSingh9886/mathy-6b1ffb436ee1c7bb16e4cfb1).

### Hugging Face — **dataset** [`Mathy`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy) (logs / eval / Trackio)

| Path | What |
| --- | --- |
| `sft/full/` | Round-1 **full-FT** k=0 train logs |
| `sft/full-k{K}/` | **full-FT** k-shot logs + recipe + eval summary |
| `sft/lora/` | LoRA train logs |
| `optuna/sft-gsm8k-lr-k{K}/` | Per-k Optuna (full-FT LR) |
| `lm_eval/runs/mathy-sft-full-k{K}-gsm8k-k{EVAL_K}-3seeds/` | full-FT eval tree |
| `trackio/mathy-sft/` | Trackio DB + PNG charts |

---

## Mac Mini wall-clock diary (blog numbers)

What a **16 GB Apple M4 Mac Mini** actually spent on the Mathy pipeline so far. Times are wall-clock from logs (tmux / `train.log` / result JSON timestamps), not GPU-only. Useful for “can you research post-train on a Mini?” write-ups: yes — overnight evals, evening HPO, overnight-ish full SFT.

**Machine:** Mac mini (M4, 16 GB unified) · PyTorch **2.15** MPS · transformers **5.23** · TRL **1.16** · bf16 + `pad_to_multiple_of=64`.

### Headline totals

| Stage | What ran | Wall-clock | Notes |
| --- | --- | ---: | --- |
| **Baseline lm-eval** | GSM8K test n=1319 · **k=1…5** × seeds `{7,42,1234}` = **15** cells · greedy · `batch=32` · `max_gen=1024` · fp16 | **~14.6 h** | `2026-12-11 05:52 → 20:27 IST` · **no k=0** in this sweep |
| **k=0 add-on** | same recipe · **k=0** (system + question only) × 3 seeds | **~2 h** | done `2026-12-12 23:45 IST` · zero-shot format floor |
| **Optuna Round-1 (full FT LR)** | 8 trials · 2048/256 · 1 epoch · bf16 bs=4 · TPE + MedianPruner | **~2.8 h** | best `lr≈1.575e-4` |
| **Full-data SFT** | packing · bf16 **bs=2** · early-stop patience 2 · stopped @ ep3 | **~3.94 h** train | best `eval_loss=0.4695` @ ep1 · Hub `mathy-sft` |
| **LoRA Optuna (lr+r+α)** | 8+1 trials (resume after fail) · same 2k fidelity | **~5.2 h** | best trial 2 · `lr≈2.61e-4` · `r=16` · `α=128` · `eval_loss=0.4919` |

**One-day story:** start a k×seed baseline in the morning → Optuna after dinner → kick full SFT before bed. All unattended under `tmux` (optional personal `~/.local/bin/posttrain-notify` for macOS pings — not in-repo).

### lm-eval k×seed (detail)

| k | Typical wall / seed | 3 seeds |
| ---: | ---: | ---: |
| 1 | ~42–43 min | ~2.1 h |
| 2 | ~45–49 min | ~2.4 h |
| 3 | ~56–62 min | ~3.0 h |
| 4 | ~65–72 min | ~3.4 h |
| 5 | ~74–76 min | ~3.8 h |
| **All 15** | | **~14.6 h** |

Source: `outputs/lm_eval/SmolLM2-360M-Instruct-reasoning-gsm8k-k1-5-3seeds/ksweep_3seeds.log` + per-cell `results_*.json` timestamps.

### Optuna Round-1 (detail)

| Trial | State | Train runtime (Trainer) | Approx wall |
| ---: | --- | ---: | ---: |
| 0–3 | COMPLETE | **~26.2–26.5 min** each (`train_runtime≈1570–1591 s`) | ~1.75 h sum |
| 4–7 | PRUNED | — | ~5–20 min each · ~1 h sum |
| **Study** | 4 complete + 4 pruned | | **~2 h 49 min** end-to-end |

Best: trial 3 · `lr≈1.575e-4` · `eval_loss≈0.476`. Artifacts: [`Mathy/optuna/`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main/optuna).

### Full SFT (done)

| Field | Value |
| --- | --- |
| Config | `configs/sft.yaml` · LR Optuna best · packing · bs=2 · 4 epochs · early-stop patience 2 |
| Result | Early-stopped @ **epoch 3** · best = **checkpoint-1966 (ep1)** · `eval_loss=0.4695` |
| Train | `train_runtime=14199 s` (**3.94 h**) · `train_loss=0.314` · steps 5898 |
| Eval path | ep1 0.4695 → ep2 0.4699 → ep3 0.5755 → reload best |
| Hub | [`mathy-sft`](https://huggingface.co/YuvrajSingh9886/mathy-sft) · artifacts [`Mathy/sft/full`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main/sft/full) |
| Trackio charts | [`Mathy/trackio/mathy-sft`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main/trackio/mathy-sft) |

### LoRA Optuna Round-1 (done)

| Field | Value |
| --- | --- |
| Config | `configs/sft_lora_optuna.yaml` · search lr + r + α · 2k/256/1 epoch |
| Best | trial **#2** · `eval_loss=0.4919` · **lr≈2.61e-4 · r=16 · α=128** |
| Runner-up | #7 @ 0.4995 (`lr≈1.57e-4`, r=8, α=128) |
| Artifacts | [`Mathy/optuna/sft-lora-hpo`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main/optuna/sft-lora-hpo) · Trackio [`trackio/mathy-sft-lora-optuna`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main/trackio/mathy-sft-lora-optuna) |

**Note:** Full-data LoRA retrain with these HPs was **started then stopped** (2026-12-12 evening) — agenda pivoted to finish **prompt-only k=0** before more FT.
### Ablation: fused AdamW on MPS (2026-12-12)

Cancelled the default-AdamW full SFT (~2.32 s/it steady) and restarted with `optim: adamw_torch_fused`.

| Setup | Steady s/it (mean) |
| --- | ---: |
| Default AdamW (bs=2 packing, steps ≥100) | **2.32** |
| `adamw_torch_fused` (same, steps ~20–36) | **2.32** |

**Verdict:** no wall-clock win here — forward/backward + packing dominates; optimizer step is a rounding error on this workload. Keep fused on anyway (correct default on modern torch/MPS; helps more when the model is tiny or step count is huge with cheap forwards).

### Takeaways for a Mini blog

- **Eval dominates calendar time** for a careful baseline (k×seed × long `max_gen`) — budget a workday.
- **HPO is cheap** if you keep fidelity low (2k subset + pruner); Round-1 fit in an evening.
- **Full FT of 360M is overnight-scale**, not weekend-scale — packing helps tokens/step; 16 GB still caps batch hard.
- **Fused AdamW ≠ free speedup** for full 360M SFT on MPS; measure before claiming it.
- Expect MPS to be **several× slower than a mid CUDA GPU**; the point is ownership, privacy, and iteration without a cloud bill — not winning a throughput race.

### SFT metrics researchers actually watch (Trackio)

From [TRL SFT logged metrics](https://huggingface.co/docs/trl/sft_trainer) + common practice:

| Keep / chart | Why |
| --- | --- |
| **`loss` / `eval_loss`** | Primary fit signal; early-stop on `eval_loss` |
| **`grad_norm`** | Exploding/vanishing grads; LR too high |
| **`learning_rate`** | Confirm schedule / warmup |
| **`entropy`** | Predictive uncertainty — collapse vs healthy learning |
| **`num_tokens`** | Data progress (esp. with packing) |
| **Throughput** | `train_tokens_per_second` (+ `train_runtime` elapsed); eval: `eval_runtime`, `eval_samples_per_second`, **`eval_tokens_per_second`** |
| **`elapsed_sec`** | Wall clock since train start (blog timings) |

| Drop | Why |
| --- | --- |
| **`mean_token_accuracy`** | Teacher-forcing top-1 ≠ GSM8K answer accuracy — misleading on dashboards |

Wired for **next** runs (LoRA Optuna / later SFT): drop token-acc from logs; enable `include_num_input_tokens_seen`; enrich eval tok/s + `elapsed_sec`. Current full SFT mid-flight keeps old logging until it finishes.

---

## Decisions finalized (2026-12-11)

Locked choices for the current SmolLM2 re-baseline + Optuna Round-1. Each row = what / why / how + source.

| Decision | What | Why | How / where | Sources |
| --- | --- | --- | --- | --- |
| Baseline model | `HuggingFaceTB/SmolLM2-360M-Instruct` | v1 ctx=2048 truncated long CoT; SmolLM2 ctx=**8192**; official post-train is SFT→DPO (no GRPO card) | `configs/{eval,sft,grpo}.yaml` | HF model card; SmolLM2 paper |
| Eval tags | `<reasoning>` / `<answer>` | Match SFT/GRPO reward contract; stock `####` overstates format | `src/eval/tasks/gsm8k.yaml` | prior v1 WORKLOG tables |
| Eval decode | greedy, `batch=32`, `max_gen=1024` | Less length-truncation than 512 on 8k ctx | `configs/eval.yaml` | HF gen_config; length tables below |
| Eval design | **k=0…5** × seeds `{7,42,1234}` on **test** (n=1319) | k=0 = format floor (system+question only); k≥1 = demos | `scripts/eval_gsm8k_ksweep_seeds.sh` | lm-eval fewshot_random_seed |
| Artifacts | wipe local + delete HF dataset, re-upload after sweep | Clean SmolLM2-only dumps | `uv run eval-push` (one-shot handoff scripts removed) | `src/eval/artifacts.py` |
| SFT mode | **full-param** FT (`lora.enabled: false`) | Small 360M fits Mac; want full capacity for format+math | `configs/sft.yaml` | — |
| Precision | **bf16** AMP on MPS | Works on M4; confirmed with multi-step train | `bf16: true` + `pad_to_multiple_of: 64` | [HF Apple Silicon](https://huggingface.co/docs/transformers/en/apple_silicon); [PyTorch #139390](https://github.com/pytorch/pytorch/pull/139390); endurance probe OK |
| Batch | **`bs=2` locked** (bf16 + packing) | Packing fills `max_length=512` (~2–3× mem vs unpacked). Short probe bs=4 OK; full run **OOM ~step 25**. bs=2 durable | `per_device_train_batch_size: 2` | crash `_crash_step25/` 2026-12-12 |
| Full SFT | LR 1.575e-4 · packing **on** · 4 epochs · early-stop patience 2 on `eval_loss` · **full** train+test | Optuna best → full data; packing for short GSM8K chats; eval each epoch on all 1319 test | `configs/sft.yaml` → Hub **`mathy-sft`** | Optuna in [`Mathy`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy)/`optuna/` |
| Hub naming | **Mathy** umbrella | One artifacts dataset; stage models `mathy-sft` / `mathy-grpo` | `configs/*`, `src/eval/artifacts.py` | locked 2026-12-12 |
| Optuna metric | minimize `eval_loss` | Cheap proxy before GSM8K re-eval | `configs/sft_optuna.yaml` | — |
| Optuna fidelity | **fixed** first-2048 train + first-256 test; 1 epoch (~512 steps @ bs4) | Not full GSM8K every trial; same slice all trials | `max_train_samples=2048` (HF order, no shuffle) | [Google Tuning Playbook — steps](https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/number-of-steps); [HPO Cookbook multi-fidelity](https://oa.tib.eu/renate/server/api/core/bitstreams/835350c5-33d7-483e-913b-033882269db0/content) |
| Optuna prune | `MedianPruner` on `eval_loss` each eval | Kill bad LRs early | `OptunaPruningCallback`; `n_startup_trials=2` | [Optuna pruning tutorial](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html) |
| Optuna budget | **`n_trials=8` + `TPESampler`** (for now) | Cheap Round-1 scout on 1D LR + M4 wall-clock — **not** Optuna’s recommended TPE budget | `configs/sft_optuna.yaml` `study.n_trials` / sampler | See [Optuna trial budget](#optuna-trial-budget-8--tpe-for-now) |
| LR search | log-uniform **`1e-5` → `1e-3`** | See [Learning rate](#learning-rate-full-ft-vs-lora) | `configs/sft_optuna.yaml` `search.learning_rate` | TRL PEFT table; [alignment-handbook SmolLM2-360M](https://github.com/huggingface/alignment-handbook/blob/main/recipes/smollm2/sft/config_smol.yaml) `lr=1e-3` |
| Subset | **not** a searched HP | One fixed fidelity for fair LR ranking; winner → full-data retrain | `subset_policy=first_n_hf_order_fixed` | Google playbook Round-1/2 |
| Pipeline | ksweep → tables → HF → Optuna | Round-1 done; launch sweeps with `scripts/sweep.sh` | `CONFIG=configs/sft_optuna.yaml` | — |
| Tracking | **Trackio** (`report_to=trackio`) | TRL-recommended; local + HF Space; free | `tracking:` in `sft.yaml`; Space `YuvrajSingh9886/smollm-gsm8k-trackio` | [Trackio](https://huggingface.co/docs/trackio/en/index); [TRL Trackio](https://huggingface.co/docs/trl/trackio_integration) |
| Local research logs | `train.log` + `metrics.jsonl` + `run_snapshot.json` | Blog/repro audit trail beyond the dashboard | every run/trial under `outputs/…` | — |
| Accelerate | Trainer-managed (already a dep) | Single MPS Mac — no multi-GPU; don’t pass `device_map` | removed manual `device_map="mps"` | [Accelerate MPS](https://huggingface.co/docs/accelerate/usage_guides/mps); [HF Apple Silicon](https://huggingface.co/docs/transformers/en/apple_silicon) |

### Learning rate (full FT vs LoRA)

`2e-4`…`1e-3` is the usual **LoRA** band, not full-param FT:

| Setting | Typical LR | Source |
| --- | --- | --- |
| TRL SFT **full FT** default | **2e-5** | [TRL SFTConfig](https://huggingface.co/docs/trl/sft_trainer) / [trl/scripts/sft.py](https://github.com/huggingface/trl/blob/main/trl/scripts/sft.py) |
| TRL SFT **LoRA** (~10×) | **2e-4** | [TRL PEFT integration](https://huggingface.co/docs/trl/peft_integration) |
| Unsloth LoRA start | **2e-4** | [Unsloth LoRA hyperparams](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide) |
| HF SmolLM2-**360M** SFT from **base** | **1e-3** | [alignment-handbook `config_smol.yaml`](https://github.com/huggingface/alignment-handbook/blob/main/recipes/smollm2/sft/config_smol.yaml) |
| HF SmolLM2-1.7B SFT from base | **3e-4** | same recipes + [SmolLM2 paper §5.2](https://arxiv.org/html/2502.02737) |

We are on **full-param** FT of an already-**Instruct** checkpoint (not base→SFT). Old Optuna band `1e-6…5e-5` was too tight/low vs HF’s 360M recipe. **Finalized search: `1e-5…1e-3` log-uniform** so both TRL’s 2e-5 and HF’s 1e-3 sit inside the range (Google: don’t put the optimum on the boundary).

### Optuna trial budget (`8` + TPE for now)

**Current Round-1:** `n_trials=8` with default **`TPESampler`** + `MedianPruner`. That was a **pragmatic Mac Mini budget** (1D LR only, ~20–30 min/full trial on the 2k subset, unattended overnight-ish), **not** a claim that TPE has converged.

| Claim | Reality |
| --- | --- |
| Optuna’s own TPE guidance | Recommended budget ≈ **100–1000** trials ([sampler comparison table](https://optuna.readthedocs.io/en/stable/reference/samplers/)) |
| Very small budgets (&lt;20) | Docs/community often prefer **GP** over TPE for sample efficiency |
| What `8` is good for | Coarse Round-1 scout / log-scale coverage before full-data retrain |
| What `8` is **not** | Settled proof of the global LR optimum |

Round-1 study `sft-gsm8k-lr-bs4-bf16-sub2k` (fixed first-2048 train / first-256 test, 1 epoch, bf16 bs=4):

| Trial | State | LR | eval_loss |
| ---: | --- | ---: | ---: |
| 0 | COMPLETE | 5.61e-5 | 0.479 |
| 1 | COMPLETE | 7.97e-4 | 0.580 |
| 2 | COMPLETE | 2.91e-4 | 0.494 |
| **3** | **COMPLETE** | **1.58e-4** | **0.476** ← best |
| 4 | PRUNED | 2.05e-5 | 0.505 |
| 5 | PRUNED | 2.05e-5 | 0.505 |
| 6 | PRUNED | 1.31e-5 | 0.527 |
| 7 | PRUNED | 5.40e-4 | 0.723 |

Local: `outputs/optuna/sft-gsm8k-lr/{best.json,trial-*,*.db}`. Hub: [`Mathy/optuna/`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main/optuna). Treat best LR as a **Round-1 starting point**, not final.

**Future:** bump to ~**15–25** trials on the same 1D space (resume SQLite study), and/or try a **log grid** / **GPSampler** for a tighter Round-1.

### Full-data SFT (post Optuna)

| Field | Choice |
| --- | --- |
| LR | **1.575e-4** (Optuna best) |
| Data | full GSM8K train + **full test** as eval (`max_*_samples: null`) |
| Epochs | **4** + `EarlyStopping` on `eval_loss` (patience 2) |
| Eval | `eval_strategy: epoch` (full test each epoch) |
| Packing | **true** — GSM8K chats are short; packing fills `max_length=512` for better MPS utilization (was false only for simpler Optuna subset debugging) |
| Batch | **bs=2** bf16 packing (bs=4 packing OOM ~step 25 on 16GB; short probe had lied) |

### Pipeline (eval → HPO)

```mermaid
flowchart LR
  A[lm-eval k×seed sweep] --> B[aggregate SUMMARY + WORKLOG]
  B --> C[HF dataset upload]
  C --> D[Optuna LR Round-1<br/>subset 2048 / bf16 / MedianPruner]
  D --> E[Full-data SFT with best LR]
  E --> F[Re-eval GSM8K tags]
```

### Trackio charts to watch (Optuna)

```bash
uv run trackio show --project mathy-sft-optuna
# hosted: https://huggingface.co/spaces/YuvrajSingh9886/mathy-trackio
```

| Chart / artifact | What it tells us |
| --- | --- |
| `loss` / `eval_loss` vs step | Learning vs explode; Optuna objective |
| `grad_norm` | Instability near LR=1e-3 |
| `entropy`, `mean_token_accuracy` | Format-learning proxy |
| Run compare across `…-t{N}-lr…` | Pruned vs complete; best LR |
| Per-trial `metrics.jsonl` + `train.log` | Full audit (every Trainer log line) |

### Live lm-eval status (update as shards finish)

| Field | Value |
| --- | --- |
| Session | `tmux gsm8k-ksweep` |
| Model | SmolLM2-360M-Instruct |
| Current | **Done** — 15/15 cells · wall **~14.6 h** (see [wall-clock diary](#mac-mini-wall-clock-diary-blog-numbers)). |
| Output | `outputs/lm_eval/SmolLM2-360M-Instruct-reasoning-gsm8k-k1-5-3seeds/` |
| On finish | SUMMARY + Hub under [`Mathy/lm_eval/`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy); Optuna Round-1 **~2.8 h**; full SFT running → `mathy-sft`. |

---

## On this page

- [Naming conventions](#naming-conventions)
- [Mac Mini wall-clock diary](#mac-mini-wall-clock-diary-blog-numbers)
- [Decisions finalized](#decisions-finalized-2026-12-11)
- [Problem & format](#problem--format)
- [Stack & layout](#stack--layout)
- [Baselines first](#baselines-first)
- [GSM8K data / splits / lengths](#gsm8k-data--splits--lengths)
- [Eval harness choices](#eval-harness-choices)
- [Getting training to run at all](#getting-training-to-run-at-all)
- [SFT warm-up / Optuna](#sft-warm-up--optuna)
- [Naive rewards: correctness and format](#naive-rewards-correctness-and-format)
- [Filtering 0/k and k/k groups](#filtering-0k-and-kk-groups)
- [Presampling / pass@k](#presampling--passk)
- [GRPO on Mac Minis](#grpo-on-mac-minis)
- [Where this leaves us](#where-this-leaves-us)
- [Runs referenced](#runs-referenced)
- [Changelog](#changelog-append-only)

---

## Problem & format

For a GSM8K question we want the model to answer roughly like:

```text
<reasoning>
…step-by-step working…
</reasoning>
<answer>42</answer>
```

System prompt (SFT / GRPO / eval — `src/data/gsm8k.py` + `src/eval/tasks/gsm8k.yaml`):

```text
You are an assistant expert at solving math problems.
Think step by step inside <reasoning>...</reasoning>, then put the final numeric
answer inside <answer>...</answer>.
```

Dataset gold still uses `#### <number>`; train+eval both rewrite to `<reasoning>` / `<answer>`.

| Check (SmolLM-360M-Instruct base, 1-shot) | Score | Notes |
| --- | --- | --- |
| right number anywhere (flex) | 0.0220 | lenient extract |
| right number inside `<answer>` (strict) | 0.0038 | format cliff |
| exact tag format | ~0 cold | needs SFT |
| older stock `####` strict (deleted) | was 0.0129 | not our train format; folder removed |

---

## Stack & layout

| Stage | Tooling | Entry |
| --- | --- | --- |
| Env | `uv` + `./setup.sh` | trainer / `--worker` for vllm-metal |
| SFT | TRL `SFTTrainer` + PEFT LoRA | `scripts/train_sft.sh` · `configs/sft.yaml` |
| GRPO | TRL `GRPOTrainer` + HTTP rollouts + LoRA rsync/reload | `scripts/train_grpo.sh` · `configs/grpo.yaml` |
| Eval | Hugging Face **lm-eval** | `./scripts/evals.sh` / `scripts/eval_instruct_split.sh` · `configs/eval.yaml` |

```
configs/     sft.yaml | grpo.yaml | eval.yaml
src/sft/               TRL SFT
src/grpo/              GRPO + rollouts / sync / rewards
src/eval/              lm-eval wrapper (`uv run eval`)
src/eval/suites/       lm-eval task lists
scripts/evals.sh       lm-eval shell entry
scripts/eval_instruct_split.sh   hellaswag | gen | mc shards
WORKLOG.md             this file
```

**Decisions locked in so far**

- **Branch = experiment** (e.g. `smollm-gsm8k`); template code stays generic. Model only in `configs/*.yaml` / CLI and `outputs/…/<model-basename>/`.
- Not using smolcluster; trainer ↔ workers = TRL + OpenAI-compatible HTTP + adapter rsync + `/v1/load_lora_adapter`.
- This branch baseline = **SmolLM2-360M-Instruct** + GSM8K (v1 tables kept below for history).
- lm-eval (not lm-eval); default suite drops BBH + MMLU-Pro. Optional `SUITE=instruct_full`. Care most about **GSM8K**.
- Do **not** fork lm-eval; thin `src/eval` wrapper + official `model_args` + parquet `piqa_hf`.
- One shell entry `./evals.sh` (no duplicate `scripts/eval.sh`). Split runner for MPS OOM avoidance.
- lm-eval logprobs `batch_size` is flattened; slim suite uses `batch_size: 32` in `eval.yaml`.

---

## Baselines first

Goal: baseline **SmolLM v1 360M-Instruct** (older than SmolLM2) before our SFT/GRPO — story is RL / math post-train on a small older instruct model, not chasing SmolLM2 card parity.

**Why tagged GSM8K:** training/rewards will require `<reasoning>…</reasoning>` then `<answer>…</answer>`. Stock lm-eval `####` overstates format match. Custom `src/eval/tasks/gsm8k.yaml` rewrites prompt + few-shot gold; **`strict-match` extracts only from `<answer>`**. An earlier full-suite run with stock `####` (flex/strict **0.0205 / 0.0129**) was **deleted** and replaced so the suite baseline uses the same 1-shot tagged contract as the GSM8K-only probe.

### Run A — full instruct suite (tagged GSM8K, 1-shot)

| Field | Value |
| --- | --- |
| Model | `HuggingFaceTB/SmolLM-360M-Instruct` |
| Suite | per-task: `ifeval`, `hellaswag`, `arc_easy`, `arc_challenge`, `piqa`, `gsm8k` |
| GSM8K format | `<reasoning>` + `<answer>` (`src/eval/tasks/gsm8k.yaml`) |
| GSM8K shots | **1-shot**; chat template on |
| Device | MPS, `batch_size=8`, `max_gen_toks=256` |
| Output | `outputs/lm_eval/SmolLM-360M-Instruct-gold/` |
| Status | Done (rerun 2026-11-28) |

| Task | Metric | Score |
| --- | --- | ---: |
| hellaswag | acc_norm | 0.486 |
| arc_easy | acc / acc_norm | 0.543 / 0.471 |
| arc_challenge | acc / acc_norm | 0.288 / 0.317 |
| piqa | acc / acc_norm | 0.700 / 0.702 |
| ifeval | prompt / inst strict | 0.133 / 0.239 |
| gsm8k | (moved — see k-shot sub-exp below) | — |

MC/ifeval above are still under `…-gold/`. GSM8K for the suite was refreshed with the GRPO-style prompt and relocated into the k-shot sub-exp folder.

### Run — GRPO-prompt GSM8K k-shot × 3 few-shot seeds

| Field | Value |
| --- | --- |
| Model | `HuggingFaceTB/SmolLM2-360M-Instruct` |
| Prompt | GRPO-style system (mentions few-shot demos **if any**) + question; gold uses `<reasoning>`/`<answer>` |
| Shots | k = 0, 1, 2, 3, 4, 5 |
| Few-shot seeds | 7, 42, 1234 (mean±std over seeds) |
| Seed meaning | Seeds are **`fewshot_random_seed`** (which demos go in the prompt), **not** generation RNG — decode is greedy (`do_sample=false`), so ±std is demo-choice variance; k=0 is identical across seeds because there are no demos. |
| Decode | greedy · batch=32 · max_gen=1024 |
| Output | `outputs/lm_eval/SmolLM2-360M-Instruct-reasoning-gsm8k-k1-5-3seeds/` |
| HF artifacts | https://huggingface.co/datasets/YuvrajSingh9886/Mathy (under `lm_eval/`) |
| Status | **Done** (k=0 finished 2026-12-12 23:45 IST) |

**What the scores mean (GSM8K test, n=1319)**

Each cell is **accuracy = fraction of test questions whose extracted number matches the gold answer** (0–1). Mean±std is over the 3 few-shot seeds `{7,42,1234}` (which demos are in the prompt — decode is greedy, so std is demo-choice variance, not sampling noise).

| Metric | lm-eval name | What it checks |
| --- | --- | --- |
| **flex** | `exact_match,flexible-extract` | Correct final number appears **anywhere** in the model output (regex over the whole string). Ignores whether tags exist. |
| **strict** | `exact_match,strict-match` | Correct number is inside a closed **`<answer>…</answer>`** tag only. Matches our SFT/GRPO contract. |

So: **flex ≈ “got the math somehow”**; **strict ≈ “got the math in the required format.”** Gap (flex − strict) = right answer but wrong/missing tags.

**Accuracy by k-shot** (Base Instruct; from `results_*.json`)

| k | flex (any number) | strict (`<answer>` only) |
| ---: | ---: | ---: |
| 0 | 0.0819±0.0000 | 0.0000±0.0000 |
| 1 | 0.0872±0.0053 | 0.0470±0.0015 |
| 2 | 0.0890±0.0122 | 0.0826±0.0103 |
| 3 | 0.0869±0.0038 | 0.0826±0.0027 |
| 4 | 0.0854±0.0024 | 0.0821±0.0016 |
| 5 | 0.0917±0.0157 | 0.0882±0.0134 |

**Trace format (% of outputs; mean±std over 3 seeds)** — inlined here (no separate SUMMARY.md)

| Pattern | k=0 | k=1 | k=2 | k=3 | k=4 | k=5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both `<reasoning>`…`</reasoning>` | 0.0±0.0% | 91.6±0.6% | 93.3±0.2% | 93.0±0.5% | 93.1±0.3% | 92.9±0.2% |
| Both `<answer>`…`</answer>` | 0.0±0.0% | 52.4±1.3% | 88.6±0.9% | 91.9±0.5% | 92.6±0.3% | 92.6±0.4% |
| Proper format (reasoning **and** answer tags) | 0.0±0.0% | 52.1±1.3% | 88.6±0.9% | 91.9±0.6% | 92.6±0.3% | 92.6±0.4% |
| No tags, step-by-step prose | 99.8±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% |
| Opened but never closed | 0.0±0.0% | 47.3±1.3% | 10.8±0.8% | 7.5±0.6% | 7.1±0.3% | 7.2±0.3% |
| Closed without opening | 0.0±0.0% | 0.1±0.1% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% |

**Why k=0 matters:** structure floor with **no demos** (system + question only). At k=0, proper tags ≈ **0%** and strict = **0** (nothing to extract from `<answer>`), while flex is still ~8% from untagged prose. Seeds match exactly at k=0 (no demos to vary).

**Read:** demos (k≥1) teach tags; best base **strict** is still **k=5** (0.0882±0.0134).

### Locked eval design (2026-12-13)

**Thesis:** stacking more few-shot demos to “teach” the tag format defeats the point of fine-tuning. SFT (full / LoRA) should internalize `<reasoning>`/`<answer>` so that **after GRPO**, the format reward is already satisfied and GRPO can focus on **correct answers inside that structure**. Any “brownie points” from SFT on GSM8K accuracy at the structure floor (k=0) are a bonus — not a substitute for GRPO.

| Role | k | Seeds | Who |
| --- | ---: | --- | --- |
| **Few-shot anchors** (prompt-only, base tables) | 0…5 | eval `{7,42,1234}` | **Base Instruct** (historical) |
| **Structure floor** (Round-1 FT @512 / LoRA / GRPO) | **0** | eval `{7,42,1234}` | Post-SFT / post-GRPO — system + question only |
| **k-shot FT (active)** | **2** and **3** | train demos **`fewshot_seed=7` only**; **eval `{7,42,1234}` at same k** | Full-FT Optuna → full-data SFT → lm_eval |

**Seeds (locked):** every lm_eval run = **3 seeds `{7,42,1234}`** → mean±std (usual). Only the *training* few-shot demos baked into FT chats use seed **7**. Do not drop eval to a single seed.

Compare narrative: **Base k=2 / k=3** (prompt demos) vs **SFT/LoRA/GRPO k=0** (weights carry format). Round-1 FT scores stay k=0 only. **k=5 FT dropped** (OOM); **k=4 FT wiped**. New FT bakes **seed=7** demos into train.

**Train window (active):** **`max_length=2048`**, **`packing: false`**, bs=1. Covers k=2 full max 1267 and k=3 max 1519.

**Docs rule:** results live in **this WORKLOG** (and `README.md` only). Sync: `uv run python scripts/sync_worklog.py h2h`.

<!-- AUTO:GSM8K_H2H -->

### Head-to-head (verified) — structure floor vs few-shot anchor

| Model | k | strict mean±std | flex mean±std | proper tags % |
| --- | ---: | ---: | ---: | ---: |
| Base Instruct | 0 | 0.0000±0.0000 | 0.0819±0.0000 | 0.0±0.0% |
| Base Instruct | 3 | 0.0826±0.0027 | 0.0869±0.0038 | 91.9±0.6% |
| Base Instruct | **5** | 0.0882±0.0134 | 0.0917±0.0157 | 92.6±0.4% |
| **SFT full-FT @512** (`final/`) | **0** | **0.1486±0.0000** | **0.1494±0.0000** | **96.6±0.0%** |
| **SFT LoRA @512** (`final/`) | **0** | **0.1721±0.0000** | **0.1729±0.0000** | **96.8±0.0%** |
| GRPO full-FT | 0 | — | — | — |
| GRPO LoRA | 0 | — | — | — |

_Auto-synced from verified `results_*.json` · seeds [7, 42, 1234]_

<!-- /AUTO:GSM8K_H2H -->

<!-- AUTO:GSM8K_FT_TAGS -->

### Trace format — fine-tuned vs base anchors (structure floor)

All FT columns are **k=0** (no demos) unless noted. Base k=5 is the few-shot anchor. New FT runs (k-shot FT, GRPO, …) get a column here when their `answers_gsm8k.json` exist.

| Pattern | Base k=0 | Base k=5 | SFT-full @512 k=0 | LoRA @512 k=0 | GRPO-full k=0 | GRPO-LoRA k=0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both `<reasoning>`…`</reasoning>` | 0.0±0.0% | 92.9±0.2% | 96.6±0.0% | 96.8±0.0% | — | — |
| Both `<answer>`…`</answer>` | 0.0±0.0% | 92.6±0.4% | 96.6±0.0% | 96.8±0.0% | — | — |
| Proper format (reasoning **and** answer tags) | 0.0±0.0% | 92.6±0.4% | 96.6±0.0% | 96.8±0.0% | — | — |
| No tags, step-by-step prose | 99.8±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | — | — |
| Opened but never closed | 0.0±0.0% | 7.2±0.3% | 3.4±0.0% | 3.2±0.0% | — | — |
| Closed without opening | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | — | — |

_Auto-synced tag counts from `answers_gsm8k.json` · seeds [7, 42, 1234]_

<!-- /AUTO:GSM8K_FT_TAGS -->


### Run — SFT full-FT best ckpt · k=0 × 3 seeds

| Field | Value |
| --- | --- |
| Model | `outputs/sft-gsm8k-full/final` (ep1 best, `eval_loss=0.4695`) |
| Prompt | same GRPO-style system + question; **no demos** |
| Shots | k = **0** only |
| Seeds | 7, 42, 1234 (identical scores — no demos) |
| Decode | greedy · batch=32 · max_gen=1024 |
| Output | `outputs/lm_eval/mathy-sft-full-gsm8k-k0-5-3seeds/` |
| Status | **Done** (`2026-12-13 01:55 IST`) |

**Scores (n=1319; per-seed + mean±std)**

| seed | flex | strict (`<answer>`) |
| ---: | ---: | ---: |
| 7 | 0.1494 | 0.1486 |
| 42 | 0.1494 | 0.1486 |
| 1234 | 0.1494 | 0.1486 |
| **mean±std** | **0.1494±0.0000** | **0.1486±0.0000** |

**Trace format (%; identical across seeds, n=1319)**

| Pattern | k=0 |
| --- | ---: |
| Both `<reasoning>`…`</reasoning>` | 96.6% |
| Both `<answer>`…`</answer>` | 96.6% |
| Proper format (reasoning **and** answer tags) | 96.6% |
| No tags, step-by-step prose | 0.0% |
| Opened but never closed | 3.4% |

**Read:** Full-FT at k=0 **beats base k=5** on strict (0.1486 vs 0.0882) and matches/exceeds base k=5 format without demos — supports the thesis that SFT internalizes structure.

### Run — SFT LoRA best ckpt · k=0 × 3 seeds

| Field | Value |
| --- | --- |
| Model | `outputs/sft-lora-gsm8k-full/final` (Optuna best lr≈2.61e-4 · r=16 · α=128) |
| Prompt | same GRPO-style system + question; **no demos** |
| Shots | k = **0** only (Round-1 structure floor — not a k-sweep) |
| Seeds | 7, 42, 1234 (identical scores — no demos) |
| Decode | greedy · batch=32 · max_gen=1024 |
| Output | `outputs/lm_eval/mathy-sft-lora-gsm8k-k0-5-3seeds/` |
| Hub | [`mathy-sft-lora`](https://huggingface.co/YuvrajSingh9886/mathy-sft-lora) · [`lm_eval/…/mathy-sft-lora-gsm8k-k0-3seeds`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main/lm_eval/runs/mathy-sft-lora-gsm8k-k0-3seeds) |
| Status | **Done** (`2026-12-13`) |

**Scores (n=1319; per-seed + mean±std)**

| seed | flex | strict (`<answer>`) |
| ---: | ---: | ---: |
| 7 | 0.1729 | 0.1721 |
| 42 | 0.1729 | 0.1721 |
| 1234 | 0.1729 | 0.1721 |
| **mean±std** | **0.1729±0.0000** | **0.1721±0.0000** |

**Trace format (%; identical across seeds, n=1319)**

| Pattern | k=0 |
| --- | ---: |
| Both `<reasoning>`…`</reasoning>` | 96.8% |
| Both `<answer>`…`</answer>` | 96.8% |
| Proper format (reasoning **and** answer tags) | 96.8% |
| No tags, step-by-step prose | 0.0% |
| Opened but never closed | 3.2% |
| Closed without opening | 0.0% |

**Read:** LoRA k=0 **beats full-FT @512** on strict (0.1721 vs 0.1486) with matching tag quality (~96.8% vs 96.6%).

### Reward-format checks (post SFT/GRPO)

Same checks as the reward parser (`src/grpo/rewards.py`):

| Checks | Base k=0 | Base k=5 | SFT-full k=0 | LoRA k=0 | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| right number anywhere (flex) | 0.0819 | 0.0917±0.0157 | **0.1494** | **0.1729** | flexible-extract |
| right number in `<answer>` (strict) | 0.0000 | 0.0882±0.0134 | **0.1486** | **0.1721** | strict-match |
| exact / proper tag format | ~0% | 92.6% | **96.6%** | **96.8%** | both tag pairs |
| answer **and** format | ~0 | ≈strict | ≈strict (flex≈strict) | ≈strict (flex≈strict) | flex−strict gap tiny post-FT |

---

## GSM8K data / splits / lengths

| Split | Size | Role |
| --- | --- | --- |
| `train` | 7,473 | SFT / GRPO / few-shot exemplars |
| `test` | 1,319 | Held-out eval (no official val split) |

**Contamination / recipe notes**

- Eval always on **test**; 5-shot draws from **train** (standard).
- SmolLM2-**360M**-Instruct SFT data (`smol-smoltalk`) excludes advanced math — unlikely trained on GSM8K train.
- FineMath pretrain claimed decontam vs GSM8K; **1.7B** SmolTalk path is different (MetaMath etc.).

**Token lengths** — SmolLM2-360M-Instruct tokenizer. `max_length` must cover **full chat** (prompt + gold assistant), not prompt alone.

### SFT train chats with k demos in prompt (`fewshot_seed=7`, n=7473)

Demos from train (exclude self). Measured `2026-12-13`.

| k | full mean | full p95 | **full max** | prompt mean | prompt max | demos≈ share of prompt | #>1472 | #>2048 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 253 | 386 | 606 | 112 | 275 | ~0% | 0 | 0 |
| **3** | **882** | **1126** | **1519** | **742** | **1366** | **~84%** (mean ~639 tok) | 4 | 0 |
| **2** | **673** | **890** | **1267** | **532** | **993** | | 0 | **0** |
| 5 (dropped FT) | **1302** | **1594** | **2021** | **1161** | **1855** | **~89%** (mean ~1058 tok) | 1130 | 0 |

| k | demos+wrappers mean / p95 / max | prompt/full (mean) | system toks | gold assistant body max |
| ---: | --- | ---: | ---: | ---: |
| 0 | 9 / 9 / 9 | 0.44 | 43 | 468 |
| 3 | 639 / 849 / 1213 | 0.84 | 43 | 468 |
| 5 | 1058 / 1325 / 1754 | 0.89 | 43 | 468 |

**Locked:** **`max_length=2048`**, **`packing: false`** for **k=2 / k=3** FT Optuna — covers k=2 max 1267 and k=3 max 1519.

Round-1 FT/LoRA used **`max_length=512`** (no demos in train; full-chat max 606, 25/7473 >512).

**Train k=0 baseline slices** (n=7473; no demos)

| slice | mean | median | p90 | p95 | p99 | max | >512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reasoning body | 119.2 | 108 | 193 | 226 | 285 | 446 | 0 |
| assistant (tagged) | 138.6 | 127 | 213 | 246 | 306 | 468 | 0 |
| prompt (sys+user+gen) | 112.3 | 108 | 142 | 153 | 182 | 275 | 0 |
| full chat seq | 252.8 | 240 | 348 | 386 | 461 | 606 | **25** |

**Test** (n=1319): full chat mean 257.1 / median 249 / p95 384 / max 589 / **7** >512. Assistant max 429; prompt max 240. No separate `max_prompt_length` in configs — prompts alone never approach 512.

**Hist — train full chat seq (bin=64)**

```
128–191  ##################                       1370
192–255  ######################################## 3027
256–319  #########################                1909
320–383  ##########                               783
384–447  ####                                     285
448–511  #                                        74
512–575                                           20
576–639                                           5
```

**Hist — train assistant tagged (bin=64)** — mass in 64–191; max 468 (none >512).

**Hist — train prompt-only (bin=32)** — mass in 96–127; max 275.

**Config choice:**
- Round-1 (k=0 demos): `max_length=512` packing on — covers p99 461; truncates 25/7473 (~0.3%).
- **k-shot FT (active):** `max_length=2048` packing **off** — k=2 / k=3 maxima (1267 / 1519).
- Eval `max_gen_toks` = **1024**. Assistant / GRPO `max_completion_length` = **512** (gold assistant max 468).

---

## Eval harness choices

| Attempt | Harness | Outcome |
| --- | --- | --- |
| 1 | lm-eval Open LLM Leaderboard v1 tasks | Too old vs SmolLM2 reporting; cancelled mid-run |
| 2 | lm-eval 0.13 + built-in SmolLM2-like tasks | Adopted; `./evals.sh <model>` |
| — | Output dirs | Use model basename only (`outputs/lm_eval/SmolLM2-360M-Instruct/`), not `…-instruct` suffix |

Smoke / full:

```bash
./evals.sh HuggingFaceTB/SmolLM2-360M-Instruct --limit 8
./evals.sh HuggingFaceTB/SmolLM2-360M-Instruct
SUITE=math ./evals.sh Qwen/Qwen2.5-0.5B-Instruct   # gsm8k|5
```

---

## Getting training to run at all

| Issue | Fix | Status |
| --- | --- | --- |
| MPS OOM at bs≥8 / early bf16 | bs=4, watermark `0.0`, `MpsCacheCallback` every 5 steps | locked |
| MPS graph-cache growth (variable lengths) | `pad_to_multiple_of: 64` | locked ([HF docs](https://huggingface.co/docs/transformers/en/apple_silicon)) |
| bf16 “unsupported” myth | M4 + torch 2.15: bf16 matmul/autocast OK; smoke 3 steps pass | locked |
| WandB CoreWeave host | force `WANDB_BASE_URL=https://api.wandb.ai` in shell | locked |
| Chat template missing `{% generation %}` | patch SmolLM training template for `assistant_only_loss` | locked |
| Optuna litter | `save_strategy=no` + delete pruned trial dirs | locked |

- [x] Smoke SFT bf16: 3 steps, loss≈0.88
- [x] Optuna Round-1 → best `lr≈1.58e-4` (`outputs/optuna/sft-gsm8k-lr/best.json`)
- [ ] Full-data SFT with best LR
- [ ] Smoke GRPO with workers

---

## SFT warm-up / Optuna

| Field | Value |
| --- | --- |
| Config | `configs/sft.yaml` + `configs/sft_optuna.yaml` |
| Base | `HuggingFaceTB/SmolLM2-360M-Instruct` |
| Mode | **full-param** FT (`lora.enabled: false`) |
| Data | GSM8K → `<reasoning>` / `<answer>` messages |
| Round-1 subset | first **2048** train + **256** test (fixed HF order) |
| Precision | bf16 + pad_to_multiple_of 64 |
| Batch | 4 (effective 4) |
| Default LR | 2e-5 (TRL full-FT default; Optuna overrides per trial) |
| Optuna LR search | **1e-5 … 1e-3** log-uniform (**8** trials + **TPE** for now; see [budget note](#optuna-trial-budget-8--tpe-for-now)) |
| Study | `sft-gsm8k-lr-bs4-bf16-sub2k` |
| Round-1 best | trial **3**, `lr≈1.58e-4`, `eval_loss≈0.476` (`best.json`) |
| Output | `outputs/optuna/sft-gsm8k-lr/` (+ `best.json`) |
| Post-HPO | full-data SFT → re-eval GSM8K tags |
| Later HPO | try ~15–25 trials and/or GP / log-grid on same study |

---

## Naive rewards: correctness and format

Rewards (`answer_reward` + `format_reward` in `src/grpo/rewards.py`): exact numeric match from `<answer>` (else last number), plus format for non-empty `<reasoning>`/`<answer>` tags. Weights in `configs/grpo.yaml` (`[2.0, 1.0]`).

| Reward | Weight / rule | Status |
| --- | --- | --- |
| correctness | 1 if parsed answer matches gold | implemented |
| format / think | partial credit for tags | implemented (light) |
| lenient correctness | right number anywhere | TBD (reference worklog pattern) |
| tag_check partial | per-tag credit | TBD |
| exact (answer ∧ format) | higher weight | TBD |

*(After first GRPO run: paste train curves + % of rollouts missing `<answer>`.)*

---

## Filtering 0/k and k/k groups

*(Planned — same motivation as reference: GRPO advantage is ~0 when all samples share the same reward.)*

- [ ] Log % of groups that are 0/k and k/k on first GRPO run
- [ ] Filter train questions with no within-group variance
- [ ] Optionally shrink `num_generations` (config: 4) to cover more prompts/step

---

## Presampling / pass@k

*(Planned.)*

- [ ] Generate k samples per train question before RL
- [ ] Drop always-wrong / always-right under **lenient** and **strict** scoring
- [ ] Record pass@k table for base vs SFT checkpoint

---

## GRPO on Mac Minis

| Field | Value |
| --- | --- |
| Config | `configs/grpo.yaml` |
| Rollouts | vllm-metal workers (HTTP `/v1/completions`) |
| Sync | save LoRA → rsync → `/v1/load_lora_adapter` every N steps |
| `max_completion_length` | 512 |
| `num_generations` | 4 |
| Loss | `loss_type: grpo` |

*(Log worker sync bugs, importance-sampling ratios, entropy collapse, etc. here as they appear — mirror reference sections.)*

---

## Where this leaves us

**Done**

- [x] Repo layout: SFT + GRPO + lm-eval on Mac Minis · Hub brand **Mathy** (`sft/full`, `sft/lora`, `grpo/full`, `grpo/lora`)
- [x] GSM8K conversational SFT data + reward helpers
- [x] lm-eval entrypoint; tagged GSM8K task YAML
- [x] Base Instruct k=1…5 × 3 seeds (format + accuracy tables)
- [x] Optuna full-FT LR Round-1 → full-data SFT → `mathy-sft`
- [x] LoRA Optuna (lr+r+α) Round-1 → best recorded; Trackio PNGs on Hub
- [x] Worklog maintained (this file)

**Now (locked design)**

- [x] **k=0** base Instruct × 3 seeds — done (flex 0.0819, strict 0.0000 all seeds)
- [x] Rebuild base SUMMARY with k=0
- [x] Lock: **base k=5** = final few-shot anchor; **FT/LoRA/GRPO eval = k=0 only**
- [x] **Full-FT best ckpt** **k=0** × 3 seeds — done (`2026-12-13 01:55 IST`)
  - strict **0.1486±0.0000** · flex **0.1494±0.0000** (identical across seeds — expected at k=0)
  - proper tag format **96.6%** (base k=0 was ~0%; base k=5 was ~92.6% with demos)
  - vs **base k=5** strict 0.0882±0.0134: full-FT at k=0 beats prompt-only k=5 on strict
- [x] `COMPARE_GSM8K.md` SFT-full k=0 filled; SUMMARY at `outputs/lm_eval/mathy-sft-full-gsm8k-k0-5-3seeds/SUMMARY.md`
- [x] **Full-data LoRA SFT** @512 — **done**; **k=0 × 3 seeds** — **done** (strict **0.1721** / flex **0.1729** all seeds; format ~96.8%)
- [x] max1472/max2048 FT path **wiped** (local + Hub); no FT k>0 scores kept
- [x] k-shot train lengths (seed=7) recorded above; **`max_length=2048`** locked; mini2 synced
- [ ] **Full-FT Optuna k=3** — **running on mini2** (`sft-optuna-k3` → `chain-ft-k3`)
- [ ] **Full-FT Optuna k=2** — **running on mini1** (`sft-optuna-k2` → `chain-ft-k2`)
- [x] **k=4 FT sweep wiped** (baselines kept); **k=5 FT dropped** (OOM)
- [ ] GRPO full / GRPO LoRA — after compares are in place

---

## Runs referenced

| ID / folder | Stage | Model | What | Outcome |
| --- | --- | --- | --- | --- |
| `outputs/lm_eval/SmolLM-360M-Instruct-gold/` | eval | SmolLM-360M-Instruct | full suite MC/ifeval | done (GSM8K moved out) |
| `outputs/lm_eval/SmolLM2-360M-Instruct-reasoning-gsm8k-k1-5-3seeds/` | eval | SmolLM2-360M-Instruct | GRPO-prompt GSM8K k=0…5 × 3 seeds | done — tables in Baselines |
| `outputs/lm_eval/mathy-sft-full-gsm8k-k0-5-3seeds/` | eval | `sft-gsm8k-full/final` | k=0 × 3 seeds | **done** — strict 0.1486 / flex 0.1494 / format 96.6% |
| `outputs/sft-lora-gsm8k-full/` | SFT | SmolLM2 + LoRA | full-data Optuna best | **done** → Hub `mathy-sft-lora` |
| `outputs/lm_eval/mathy-sft-lora-gsm8k-k0-5-3seeds/` | eval | LoRA `final/` | k=0 × 3 seeds | **done** — strict 0.1721 / flex 0.1729 / format 96.8% |
| `outputs/sft-gsm8k-full/` | SFT | full-FT @512 | Optuna best LR → early-stop | **done** → k=0 eval done |
| — | GRPO | post-SFT | first correctness+format | not started |

---

## Changelog (append-only)

| Date | Note |
| --- | --- |
| 2026-11-24 | Scaffolded qwen math post-train (SFT/GRPO/eval); switched eval to lm-eval; measured GSM8K lengths; set max gen 512; started SmolLM2 instruct baseline eval; opened this worklog. |
| 2026-11-25 | Dropped BBH+MMLU-Pro from default suite; switched target to SmolLM-360M-Instruct (not SmolLM2); lm-eval `batch_size: 32` in yaml (removed flat-batch helper); eval in `tmux` `lm_eval-smollm`. |
| 2026-11-25 | Slim eval finished inference (~11h) then died in metrics: `xxhash` 4.x needs bytes. Pin `xxhash>=3.4,<4`; HF response cache kept — restart should score without re-running model. |
| 2026-11-25 | E2E smoke `OUT=…-smoke ./evals.sh … --limit 8` → results JSON + table, `EXIT:0`. Then full `lm_eval-smollm` restarted. |
| 2026-11-25 | `save_details: true`; wiped smoke + prior full out; restarted full with `--save-details`. |
| 2026-11-26 | Full suite OOM’d on bootstrap; added `scripts/eval_instruct_split.sh` (no CLI change). Per-task smoke OK; started grouped full split. |
| 2026-11-26 | Renamed `eval/smollm2`→`eval/suites`, `qwen_eval`→`smol_eval` (`smol-eval` entry; `qwen-math-eval` alias). |
| 2026-11-26 | Model-agnostic rename: `qwen/`→`posttrain/`, packages `sft`/`grpo`/`math_eval`, entry `math-eval`; outputs still use model basename. Restarted split eval. |
| 2026-11-26 | `math_eval`→`eval`, task lists→`suites/`, drop `scripts/eval.sh`; branch-per-experiment (`smollm-gsm8k`). |
| 2026-11-27 | Switched harness to Eleuther **lm-eval**; per-task folders default; fixed EvaluationTracker saves + readable `answers_*.json`. |
| 2026-11-27 | Custom `src/eval/tasks/gsm8k.yaml`: prompt/few-shot use `<reasoning>`+`<answer>`; strict-match = answer tags only. |
| 2026-11-27 | GSM8K-only tagged probe (`…-reasoning-gsm8k-k1/`): flex 0.0220 / strict 0.0038 (same recipe later folded into gold). |
| 2026-11-27 | Earlier stock-`####` full suite (flex/strict 0.0205/0.0129) recorded then **removed** so gold matches the tag contract. |
| 2026-11-28 | **Run A** (`…-gold/`): full suite + tagged GSM8K 1-shot — gsm8k **0.0220 / 0.0038**. |
| 2026-12-10 | Briefly deleted `…-reasoning-gsm8k-k1/`; restored by copying identical gsm8k shard from `…-gold/`. |
| 2026-12-10 | GSM8K eval prompt → GRPO-style system+question with `<reasoning>`/`<answer>`; removed redundant `…-reasoning-gsm8k-k1/`; rerunning `…-gold/gsm8k` (1-shot). |
| 2026-12-10 | New sub-exp: after k=1..5 finish, move all GSM8K shards → `outputs/lm_eval/SmolLM-360M-Instruct-reasoning-gsm8k-k1-5/` (`gsm8k`→`gsm8k-k1`). |
| 2026-12-10 | k-shot sweep done + moved; per-k tag tables live in WORKLOG (no TAG_STATS.md). Best strict = k=4 (0.0091). |
| 2026-12-11 | Cancelled Optuna LR sweep; deleted local lm-eval + HF `smollm-gsm8k-lm-eval`; switched baseline to **SmolLM2-360M-Instruct** (ctx 8k, max_gen 1024); relaunched k=1..5 × seeds 7/42/1234 in tmux `gsm8k-ksweep`. |
| 2026-12-11 | Optuna Round-1 budget: `max_train_samples=2048` (~512 steps @ bs4), not full GSM8K; post-ksweep `after_ksweep.sh` → HF upload → `tmux sft-optuna`. Keep `bf16: false` on 16GB MPS (AMP OOM earlier); M4 supports bf16 but Trainer+Adam still memory-fragile. |
| 2026-12-11 | Wired `MedianPruner` (report `eval_loss` each eval); subset = **fixed first-N HF order** for all trials (not searched). HPO trials `save_strategy=no` + prune dirs deleted. |
| 2026-12-11 | Enabled **bf16** SFT on M4 MPS: `bf16: true` + `pad_to_multiple_of: 64` (HF Apple Silicon), keep bs=4. Smoke 3 steps OK (loss≈0.88). Optuna study → `…-bs4-bf16-sub2k`. |
| 2026-12-11 | Widened Optuna LR to **1e-5…1e-3** (was 1e-6…5e-5). Rationale: 2e-4…1e-3 is LoRA/TRL-PEFT; full FT default 2e-5; HF SmolLM2-360M recipe uses **1e-3**. Documented in Decisions finalized + sources. |
| 2026-12-11 | **bf16 bsz probe:** bs=4 endurance 30 OK (~2.9s/it); bs=6 short OK then OOM; bs≥8 swap-thrash. Locked **bs=4**. Restarted lm-eval ksweep → Optuna handoff. |
| 2026-12-11 | Switched experiment tracking to **Trackio** (`report_to=trackio`, Space + local). Per-run `train.log` / `metrics.jsonl` / `run_snapshot.json`. Accelerate: Trainer-managed MPS (no `device_map`). |
| 2026-12-11 | SmolLM2 k×seed eval **done** (best strict ≈ k=5); Optuna Round-1 **done** — best `lr≈1.58e-4`. Documented that **`n_trials=8` + TPE is a current Mac scout only** (Optuna recommends ~100–1000 for TPE); future: ~15–25 trials and/or GP / log-grid. |
| 2026-12-12 | Removed one-shot `after_ksweep` / aggregate / `monitor_optuna`. Generalized Optuna entry: `scripts/sweep.sh` + `sweep.optuna_sweep` (`stage` + arbitrary `search:`); SFT config remains `configs/sft_optuna.yaml`. |
| 2026-12-12 | Locked Hub brand **Mathy** (dataset `Mathy`, models `mathy-sft` / `mathy-grpo`); merged old lm-eval + optuna datasets. Full SFT: packing bs=4 OOM → **bs=2**. Wrote **Mac Mini wall-clock diary** (ksweep ~14.6 h, Optuna ~2.8 h, SFT ~5–5.5 h projected). |
| 2026-12-12 | Cancelled mid-SFT; switched to `adamw_torch_fused`. **No speedup** vs default AdamW (~2.32 s/it both). Left fused on; documented ablation. |
| 2026-12-12 | Armed post-SFT handoff: upload `mathy-sft` + `Mathy/sft/full/`, then LoRA Optuna (`configs/sft_lora_optuna.yaml`) — search **lr + lora_r + lora_alpha**, n_trials=8, same 2k/256/1-epoch/MedianPruner recipe. |
| 2026-12-12 | Full SFT **done** (early-stop ep3, best ep1 `eval_loss=0.4695`, 3.94 h). Handoff stall fixed (log/final, not tmux death). LoRA Optuna **done** — best `#2` lr≈2.61e-4 r=16 α=128. |
| 2026-12-12 | Uploaded Trackio DBs + PNG charts → `Mathy/trackio/`. Laid out Hub stage folders `sft/{full,lora}` + `grpo/{full,lora}`. |
| 2026-12-12 | Agenda pivot: **prompting-first**. Confirmed baseline had **no k=0**. Stopped full LoRA retrain. Launched **k=0 × 3 seeds** (`tmux eval-k0`). Added `scripts/summarize_gsm8k_ksweep.py` to rebuild SUMMARY/format tables. |
| 2026-12-12 | Armed post-k0 handoff → eval **full-FT best** (`final/`, `load_best_model_at_end`). User locked FT eval to **k=0 × 3 seeds only** (no k≥1 for FT). Compare table `COMPARE_GSM8K.md`: Base / SFT-full / SFT-LoRA / GRPO; LoRA+GRPO empty until ckpts exist. |
| 2026-12-13 | Locked design: **base k=5** = final few-shot anchor (no more k-shot). Post-SFT/GRPO eval stays **k=0** (structure floor). Thesis: few-shot demos ≠ FT; SFT teaches tags so GRPO format reward is free and math is the focus. After FT k=0 eval finishes → full-data LoRA SFT (`sft_lora.yaml` Optuna best) with checkpointing + load_best → LoRA k=0 × 3 seeds. |
| 2026-12-13 | Re-measured GSM8K token lengths with **SmolLM2** tokenizer + `<reasoning>`/`<answer>` SFT chats; wrote hists + stats into WORKLOG / `outputs/data_explore/`. Confirms `max_length=512` truncates ~0.3% train full-chat outliers; no `max_prompt_length` needed (prompt max 275). |
| 2026-12-13 | Full-FT k=0 × 3 seeds **done**: strict 0.1486 / flex 0.1494 (all seeds); format 96.6%. Beats base k=5 strict (0.0882). COMPARE updated. Launched full-data LoRA SFT (`tmux sft-lora-full`). |
| 2026-12-13 | **Rule:** every finished GSM8K eval must land in WORKLOG result tables + `COMPARE_GSM8K.md` (not checklist-only). Added `scripts/sync_worklog_gsm8k_results.py` (AUTO H2H block) + wired into `after_ft_k0_eval.sh` / post-LoRA-eval. |
| 2026-12-13 | Measured **k=5 prompt** max ≈ **1949** toks (SmolLM2 chat). Added `sft_max2048` / `sft_lora_max2048` + Optuna studies; queued after LoRA k=0 (MPS busy). In-flight LoRA stays @ 512. |
| 2026-12-13 | Cloned repo on **mini2**; Optuna briefly started then **stopped** (Trackio Space 401 — should have used HF token, not disabled Space). Fixed `setup.sh` venv-symlink false fail; fresh `./setup.sh --train` now exits 0 on mini2. Inlined base format tables into WORKLOG; no more SUMMARY.md. |
| 2026-12-13 | Few-shot anchors = **k=3 and k=5**. For now train window = **k=3** ceiling → `max_length=1472`. Relaunched **full-FT LR Optuna** on mini2 (`tmux sft-optuna-max1472`, HF token + Space in config; Space 402→local Trackio fallback, training continues). |
| 2026-12-13 | Policy: mini2 = experiments; mini1 = WORKLOG/source of truth. Armed `after_optuna_max1472_mini2.sh` (Optuna → full-FT on mini2) + mini1 monitor pulls `best.json` into WORKLOG. |
| 2026-12-13 | After max1472 full-FT: **final GSM8K score** = lm_eval on **full test** at **k=3** × seeds `{7,42,1234}` (`after_full_sft_max1472_eval.sh` → mini1 WORKLOG via `sync_max1472_eval_to_worklog.py`). |
| 2026-12-13 | **Cancelled max1472** (tight ~60 tok over stress); relaunched **Optuna @ max2048** (k=5 ceiling, stress ~1949). Final eval = k=5 full test. Policy: **ask before setting `max_length`**. |
| 2026-12-13 | max2048 + `packing: true` → MPS OOM ~step 6. Set **`packing: false`** (GSM8K chats ≪ 2048) and resumed Optuna (`tmux sft-optuna-max2048`). |
| 2026-12-13 | **Cleanup:** deleted max1472 + unused `sft_lora*_max2048` forks; collapsed handoffs into parameterized `after_optuna_mini2.sh` / `after_full_sft_eval.sh`. Merged WORKLOG syncers → `sync_worklog_experiment.py` (`optuna` / `final-eval`); removed per-ceiling `.py` shims. |
| 2026-12-13 | Folded active max2048 recipe into **`configs/sft.yaml`** + **`sft_optuna.yaml`**; deleted `sft_max2048.yaml` / `sft_optuna_max2048.yaml`. |
| 2026-12-13 | Scripts cleanup: one `mini2_chain.sh`, one `handoff_k0_eval.sh`, one `sync_worklog.py`, one `hub.sh` (impl under `scripts/lib/`). Dropped per-ceiling handoff/sync forks. |
| 2026-12-13 | Queued **Optuna @ max1472** (k=3 ceiling) via `trial.train_overrides` in `sft_optuna.yaml` — starts on first free box after max2048 k=5 eval (prefer mini2). `sft.yaml` stays @2048. |
| 2026-12-13 | **Wiped** max1472/max2048 full-FT ckpts, Optuna DBs/dirs, k=5 FT lm-eval, mini2 Trackio DBs for those runs. Kept base lm-eval baselines + @512 FT/LoRA. Next train: **seed=7** k demos in FT prompts for **k=3 and k=5**. |
| 2026-12-13 | Hub: deleted `Mathy/lm_eval/runs/gsm8k-k5-s{7,42}` (max2048 FT eval uploads). No max1472/2048 model or Optuna folders were on Hub. Kept `mathy-sft` (@512), baselines, k=0 runs. |
| 2026-12-13 | Scrubbed WORKLOG H2H / locked-design of FT k>0 rows (max2048 cancelled placeholder gone). Kept base k=0/3/5 + SFT full-FT @512 k=0 scores. Sync plan matches. |
| 2026-12-13 | SFT data builder: `num_fewshot` + `fewshot_seed=7` bake demos into train prompts. Length tables + **max_length=2048** (`packing: false`) recorded in WORKLOG. Hub scrub clean of FT k>0 junk. `sync_minis.sh` + `queue_ft_kshot_optuna.sh`; mini2 synced; queue after LoRA k=0. |
| 2026-12-13 | Restored `outputs/data_explore/gsm8k_kshot_train_prompt_lengths_seed7.*` + handoff logs. Hub: `Mathy/data_explore/` via `./scripts/hub.sh data-explore`. **Seeds:** FT demos = **7** only; eval still reports mean±std over `{7,42,1234}` (lm-eval `fewshot_random_seed` — 1234 is just the 3rd eval seed, not FT). |
| 2026-12-13 | Started **k=3 full-FT Optuna on mini2** (`sft-optuna-k3`, max=2048, demos seed=7) after `sync_minis` — no longer blocked on mini1 LoRA k=0 eval. |
| 2026-12-13 | Armed `chain-ft-k3` on mini2: Optuna best → full-data SFT (`num_fewshot=3`, seed=7, max=2048, Optuna LR) → lm_eval k=3 × 3 seeds. |
| 2026-12-13 | Hub: uploaded [`mathy-sft-lora`](https://huggingface.co/YuvrajSingh9886/mathy-sft-lora) + `Mathy/sft/lora/` + Trackio `mathy-sft-lora` + clean `lm_eval/runs/mathy-sft-lora-gsm8k-k0-3seeds` (k=0 × 3 seeds only). |
| 2026-12-13 | WORKLOG: full LoRA k=0 run block (scores + tag-format table) + reward-format column filled; H2H already had proper-tags %. |
| 2026-12-13 | Added auto-synced **FT tags table** (`AUTO:GSM8K_FT_TAGS`) — one place for all fine-tuned tag counts (SFT-full, LoRA, GRPO…); `sync_worklog.py h2h` refreshes it. |
| 2026-12-13 | Confirmed k=5 full-chat max 2021 < 2048. Launched **k=5 Optuna on mini1** (`sft-optuna-k5`, parallel with mini2 k=3). |
| 2026-12-13 | **Next-run Optuna policy** (does not touch live k3/k5): one tree + rsync; separate study `.db` via `CONFIG=` or `--num-fewshot` / `--study-tag` / `--auto-study-paths`. No per-Mini git branches. GRPO stays its own stage. |
| 2026-12-13 | **Queued config unify** (`tmux queue-config-unify`): after k3+k5 Optunas finish → one `sft.yaml` (LoRA toggle) + one `sft_optuna.yaml` (`--lora`); delete `sft_optuna_k5` / `sft_lora*`; sync mini2; then **mini1 full-FT k=5** (`chain-ft-k5` ← Optuna best). |
| 2026-12-13 | **k=5 Optuna OOM** (MPS @2048, trial0 ~24%). Tried k=4 then **stopped** per user; **config unify ran first** (`max_length=2048` kept). One `sft.yaml` + `sft_optuna.yaml`; removed `sft_optuna_k5` / `sft_lora*`; synced mini2. |
| 2026-12-13 | Relaunched mini1 **k=4 Optuna** (`sft-optuna-k4`) + **chain-ft-k4** (best → full-FT → lm_eval k=4×3seeds), max=2048. |
| 2026-12-13 | **FT objective = k=3 and k=4** (not k=5). k=5 FT cancelled. Live Optunas unchanged. |
| 2026-12-13 | **Wiped k=4 FT sweeps** (Optuna/chain/outputs). Kept k=4 **baselines**. **k=2** FT on mini1: full-chat max **1267**, prompt max **993**. `sft-optuna-k2` + `chain-ft-k2`. |
| 2026-12-14 | Mini1 disk: deleted Hub-backed local copies (SFT/LoRA ckpts+`final/`, lm_eval dumps, staging). Logs kept. ~10 GB freed. |
| 2026-12-14 | Removed empty leftover dirs `outputs/sft-gsm8k-full` + `outputs/sft-lora-gsm8k-full` entirely (weights on Hub `mathy-sft` / `mathy-sft-lora`; metrics already in WORKLOG). |
| 2026-12-14 | Pruned dead `outputs/` stubs: `_mathy_stage_readme`, empty `data/`, lm_eval monitor shells, old handoff/optuna ops logs. Kept live k1/k3 handoff flags, Optuna studies, `COMPARE_GSM8K.md`, `data_explore/`. |
| 2026-12-14 | Launch **k=1 Optuna** mini1: unpack, max=1024, **bs=2** (`sft-optuna-k1` + `chain-ft-k1`). Smoke: pack OOM; unpack bs=4 OOM; unpack bs=2 OK. |
| 2026-12-13 | Chain writes per-k train YAML under `outputs/handoff/sft_kN_train.yaml` (not shared `configs/sft.yaml`) so rsync can’t clobber parallel Minis. |
| 2026-12-14 | Documented **Naming conventions**: tmux `eval-sft-full-k{K}-k{EVAL_K}`; HF models `mathy-sft-k{K}` (`final/` only); dataset `sft/full-k{K}/` + `lm_eval/runs/…`. Mid-run `checkpoint-*` stay local. |
| 2026-12-14 | Naming: spell **full-FT** vs **LoRA** everywhere (`full` in paths / `mathy-sft[-kK]` = full-FT; `-lora` = LoRA). Collection item notes + model cards updated. |

