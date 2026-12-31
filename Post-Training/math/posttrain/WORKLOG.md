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
| **mini1** (this machine / “Mini M”) | **Central:** WORKLOG + git. Currently **full-FT k=1** (+ LoRA-k1 queued after eval). |
| **mini2** | **Experiment runner:** full-FT k=3 done; **LoRA Optuna k=3** in flight. Results → mini1 WORKLOG via chain sync. |

---

## Naming conventions

`K` = few-shot demos **in the SFT train prompt**. `EVAL_K` = few-shot demos **at lm-eval time**. They are independent (usually equal for the k-shot FT arms).

**full-FT vs LoRA:** anything with `full` in the local/tmux/dataset path (or model id `mathy-sft` / `mathy-sft-k{K}` **without** `-lora`) is **full-parameter fine-tune**. LoRA is always explicit: `mathy-sft-lora`, `sft/lora-k{K}/`, `sft-lora-*`. Dataset folders always use explicit `-k0` / `-k{K}` (no bare `sft/full` or `sft/lora`).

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
| `sft/full-k0/` | Round-1 **full-FT** k=0 train logs (explicit `-k0`) |
| `sft/full-k{K}/` | **full-FT** k-shot logs + recipe + eval summary |
| `sft/lora-k0/` | LoRA k=0 train logs (explicit `-k0`) |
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
| Hub | [`mathy-sft`](https://huggingface.co/YuvrajSingh9886/mathy-sft) · artifacts [`Mathy/sft/full-k0`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main/sft/full-k0) |
| Trackio charts | [`Mathy/trackio/mathy-sft`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main/trackio/mathy-sft) |

### LoRA Optuna Round-1 (done)

| Field | Value |
| --- | --- |
| Config | `configs/sft_lora_optuna.yaml` · search lr + r + α · 2k/256/1 epoch |
| Best | trial **#2** · `eval_loss=0.4919` · **lr≈2.61e-4 · r=16 · α=128** |
| Runner-up | #7 @ 0.4995 (`lr≈1.57e-4`, r=8, α=128) |
| Artifacts | [`Mathy/optuna/sft-lora-k0`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main/optuna/sft-lora-k0) · Trackio [`trackio/mathy-sft-lora-optuna`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main/trackio/mathy-sft-lora-optuna) |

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
- [Changelog](#changelog-milestones)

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

### Baseline — Gemma-3-270m-it (`k=0, 1, 3, 5` × 3 seeds, recovered from `mini3`)

Source: `mini3:outputs/lm_eval/gemma-3-270m-it-reasoning-gsm8k-k0-1-3-5-3seeds/` (greedy, `batch=32`, `max_gen=1024`, `bfloat16` on MPS; uploaded to `YuvrajSingh9886/Mathy/lm_eval/runs/gsm8k-k{0,1,3,5}-s{7,42,1234}/__Users__yuvrajsingh3__models__gemma-3-270m-it/` + `gemma-3-270m-it-base-summary/`).

| k | strict (`<answer>`) | flex (any #) | Proper tags | Unclosed tags | No tags |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0000±0.0000 | 0.0675±0.0000 | 0.0±0.0% | 0.0±0.0% | 97.1±0.0% |
| 1 | 0.0000±0.0000 | **0.0975±0.0034** | 0.0±0.0% | 0.1±0.1% | 98.9±0.2% |
| 3 | 0.0025±0.0012 | 0.0791±0.0053 | 2.1±0.5% | 13.2±0.1% | 84.0±0.6% |
| 5 | **0.0035±0.0004** | 0.0680±0.0070 | **4.1±0.5%** | 36.6±1.8% | 58.8±1.1% |

**Read:** Unlike SmolLM2 (`92.6%` tags at `k=5`), Gemma-3-270m-it barely follows `<reasoning>`/`<answer>` from demos alone (**`4.1%` proper tags**, `36.6%` unclosed at `k=5`; `strict=0.0035`). `flex` peaks at `k=1` (`0.0975`) and **drops back to `0.0680` at `k=5`**. SFT (`0.1064–0.1112` strict at `k=1`) gives a **`30–32×` strict jump** over best base `k=5`.

### Gemma-3-270m-it — Baseline (`n=1319`, Inspect AI `hf/`, `bfloat16`, greedy `do_sample=False`, `max_tokens=1024`)

| Arm | Train k | `pass@1` (`math-verify`) | `strict_tag` (`<answer>`) | Exact tags | Unclosed | No tags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (`gemma-3-270m-it`) | — | 0.0849 | 0.0000 | 0.00% | 0.00% | 100.00% |

_All 6 earlier Gemma SFT/LoRA runs (`mathy-gemma-sft-{k0,k1,k3}`, `mathy-gemma-sft-lora-{k0,k1,k3}`) + their `Mathy` artifacts (`sft/gemma-*`, `trackio/mathy-gemma-*`, `lm_eval` runs) and local eval dirs were **invalidated and removed on `2026-12-31`**: `src/sft/train.py` overwrote Gemma's chat template with `SMOLLM_TRAINING_CHAT_TEMPLATE` (`<|im_start|>`/`<|im_end|>`), so all 6 models looped infinitely past `</answer>` (`exact_pct = 0.00%`, `0.08%` on `lora-k3`). Fixed in `gsm8k` `afcffb1` (native `<start_of_turn>`/`<end_of_turn>` preserved with `{% generation %}` markers). Retraining pending._

_Additional SFT bug caught `2026-12-31`: earlier multi-turn few-shot rows appended demos as `role: "assistant"`, and the Jinja `{% generation %}` block wrapped **every** assistant turn instead of only the target answer — so `k=1` trained on `2×` assistant turns and `k=3` on `4×` (explaining `k=3`'s fast memorization and `eval_entropy` collapse to `0.0315`). Fixed cleanly in `gsm8k-final` (`a51ebca`) by converting all SFT data to **strict single-turn** `['system', 'user', 'assistant']` with demos inside the `user` prompt, plus a startup assertion verifying single-turn roles, non-zero `assistant_masks`, and native EOS (`<end_of_turn>` / `<|im_end|>`)._

## Unsloth SFT & GRPO (`gsm8k-final`, Vast.ai RTX 3090 24GB)

Fresh single-turn GSM8K chapter starting `2026-12-31` on branch `gsm8k-final` (`241f133`) — Unsloth-accelerated SFT (LoRA & full-FT) on Vast.ai RTX 3090 24GB (`$0.213/hr`, `bf16`, `bs=16`, `eval_bs=16`, `packing=true`, `gradient_checkpointing=false`, `eval_steps=save_steps=100`, `early_stopping_patience=2`, `load_best_model_at_end=true`) with deterministic `train` (`6,726`) / `val` (`747`) split (`test = 1,319` held out strictly for final Inspect AI eval).

### Batch-size LR scaling & LoRA hyperparameters (`bs=2 → bs=16`, `X = 8`)

- **AdamW LR scaling:** Linear `×X` scaling is for SGD. For adaptive optimizers (**AdamW**), **Malladi et al. (2022)** (*"On the SDEs and Scaling Rules for Adaptive Gradient Algorithms"*) gives **square-root scaling**: $\eta_{\text{new}} = \eta_{\text{base}} \times \sqrt{B_{\text{new}} / B_{\text{base}}} = \eta_{\text{base}} \times \sqrt{8} \approx \eta_{\text{base}} \times 2.8284$.
- **LoRA `r` and `alpha`:** Left **unchanged** when scaling batch size — `r` sets subspace capacity and $\alpha / r$ is a fixed scaling factor on $BAx$, neither of which depends on batch size (**rsLoRA**, Kalajdzievski 2023, addresses scaling with *rank* $r$ via $\alpha / \sqrt{r}$, not batch size).

| Arm | Optuna LR (`bs=2`) | `r`, `α` (unchanged) | Scaled LR (`bs=16`, `×√8`) |
| --- | ---: | --- | ---: |
| LoRA `k=0` | `1.5696e-4` | `r=8, α=128` | **`4.4395e-4`** |
| LoRA `k=1, 3` | `2.6070e-4` | `r=16, α=128` | **`7.3737e-4`** |
| Full-FT `k=0` | `1.3067e-5` | — | **`3.6958e-5`** |
| Full-FT `k=1` | `2.0513e-5` | — | **`5.8021e-5`** |
| Full-FT `k=3` | `5.6115e-5` | — | **`1.5872e-4`** |

_Empirical finding (`2026-12-31`, `gemma-lora-k0`, `packing=false`, `bs=4×4=16`): `√8` LR (`4.4395e-4`) with `r=8, α=128` (`16×`) **overshot** before completing epoch 1 — early-stopped at `step 300` (ep `0.71`), `eval_loss` stalled at `0.6841`, `exact_pct` dropped `81.79% → 80.72% → 61.31%`, and `pass@1` dropped `0.0308 → 0.0348 → 0.0187`. (Also caught & removed incompatible `torchao==0.18.0` on `torch==2.6.0` that broke `gsm8k_inspect.py`'s `peft` import.) Instead of reusing old multi-turn/Mac-Mini recipes, ran fresh single-turn Unsloth Optuna tuning across all 12 arms below._

### Single-turn Unsloth Optuna Tuning (12/12, Vast.ai RTX 3090 24GB)

Config: `configs/sft_optuna.yaml` (`4ea1cac`) · `n_trials=20` · `TPESampler(seed=42)` · `MedianPruner(n_startup_trials=4, interval_steps=1)` · `packing=true` · `bs=4×4=16` · `gradient_checkpointing=true` · `lr ∈ [3e-5, 1e-3]` log-uniform · `1` epoch · `max_train_samples=2048` / `max_eval_samples=256` · `eval_steps=25` · `run_mid_inspect=False`. Uploaded to `YuvrajSingh9886/Mathy` (`optuna/<study>/`, `optuna/<study>.db`, `trackio/<project>/<project>.db`).

| Study | Best Trial | Best `eval_loss` | Complete / Pruned | Winner |
| --- | ---: | ---: | ---: | --- |
| `gemma-sft-lora-k0` | `t11` | `0.6730` | `10 / 10` | `lr=4.1714e-4, r=64, α=128` |
| `gemma-sft-lora-k1` | `t12` | `0.6555` | `9 / 11` | `lr=6.1552e-4, r=64, α=128` |
| `gemma-sft-lora-k3` | `t19` | `0.6290` | `9 / 11` | `lr=4.0383e-4, r=64, α=128` |
| `gemma-sft-full-k0` | `t11` | `0.6409` | `12 / 8` | `lr=3.0201e-5` |
| `gemma-sft-full-k1` | `t16` | `0.6090` | `13 / 7` | `lr=4.7330e-5` |
| `gemma-sft-full-k3` | `t17` | `0.5856` | `12 / 8` | `lr=4.2237e-5` |
| `smollm2-sft-lora-k0` | `t14` | `0.5383` | `14 / 6` | `lr=9.7357e-4, r=32, α=128` |
| `smollm2-sft-lora-k1` | `t14` | `0.5135` | `14 / 6` | `lr=9.7357e-4, r=32, α=128` |
| `smollm2-sft-lora-k3` | `t14` | `0.4968` | `14 / 6` | `lr=9.7357e-4, r=32, α=128` |
| `smollm2-sft-full-k0` | `t08` | `0.5223` | `10 / 10` | `lr=2.4691e-4` |
| `smollm2-sft-full-k1` | `t03` | `0.5010` | `11 / 9` | `lr=2.4480e-4` |
| `smollm2-sft-full-k3` | `t15` | `0.4904` | `10 / 10` | `lr=2.2803e-4` |

_Notes: `gemma-sft-full-*` clustered near the `3e-5` floor (`3.02e-5–4.73e-5`). `smollm2-sft-lora-*` all picked `t14` (`lr=9.74e-4, r=32, α=128`), and `smollm2-sft-full-*` all clustered tightly around `2.28e-4–2.47e-4`._

### SmolLM2-360M GRPO/DAPO — Scores & Tag Rates (`n=1319`, Inspect AI, `bf16`)

| Arm | k | Eval Mode | strict / `pass@1` | `pass@8` | `pass^8` | Proper tags | Exact tags | Any tag | Unclosed | No tags |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GRPO/DAPO LoRA** (`final/`) | **0** | Greedy (`hf/`, `T=0.0`) | **0.2092** (`0.2085` tag-strict) | — | — | **96.6%** | **96.6%** | **100.0%** | 3.4% | 0.0% |
| **GRPO/DAPO LoRA** (`final/`) | **0** | Greedy (`vllm/`, `T=0.0`) | **0.2168** | — | — | — | — | — | — | — |
| **GRPO/DAPO LoRA** (`final/`) | **0** | Sampled `k=8` (`hf/`, `T=0.7, seed=42`) | 0.1454 (`0.1454` strict_tag) | 0.4337 | 0.0159 | — | — | — | — | — |
| **GRPO/DAPO LoRA** (`final/`) | **0** | Sampled `k=8` (`vllm/`, `T=0.7, seed=42`) | 0.1446 (`0.1446` strict_tag) | 0.4344 | 0.0212 | — | — | — | — | — |
| **GRPO/DAPO LoRA** (`ckpt-600`, peak) | **0** | Live `k=8` (`unsloth_live`, `T=0.7`) | **0.1620** (`0.1619` strict_tag) | **0.4769** | 0.0197 | — | — | — | — | — |

_Final `k=0` tag counts verified directly from `inspect_pass1/*.eval` (`status=success`, `n=1319`): proper `1274/1319`, exact `1274/1319`, any_tag `1319/1319`, unclosed `45/1319`, no_tags `0/1319`._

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

**Docs rule:** results live in **this WORKLOG** (and `README.md` only). Refresh GSM8K k=0/1/3 score + format tables with `uv run python scripts/sync_worklog.py scores`.

<!-- AUTO:GSM8K_SCORES -->

### GSM8K scores — SmolLM2 Unified Inspect AI `eval-k=0` (`n=1319`, `hf/`, `bfloat16`, greedy `do_sample=False`, `max_tokens=1024`)

Replaced earlier `lm-eval` (`float16`, mixed `eval-k`) numbers with a single question-only (`eval-k=0`, zero demo variance) Inspect AI `hf/` `bfloat16` benchmark matching training precision. Note: switched off `vllm-metal 0.35.0` after catching a `-4.78 pt` regression on `smollm2-sft-lora-k0` (`0.1357` vs `0.1751` `hf/ bf16` / `0.1835` `lm-eval fp16`). LoRA adapters merged `fp32 → bf16`.

| Model | Train k | `pass@1` (`math-verify`) | `strict_tag` (`<answer>`) | Exact tags | Unclosed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base (`SmolLM2-360M-Instruct`) | — | 0.0826 | 0.0000 | 0.00% | 0.00% |
| Full-FT (`mathy-smollm2-sft-k0`) | 0 | 0.1668 | 0.1660 | 97.35% | 2.65% |
| Full-FT (`mathy-smollm2-sft-k1`) | 1 | 0.1804 | 0.1804 | 99.47% | 0.53% |
| Full-FT (`mathy-smollm2-sft-k3`) | 3 | 0.1592 | 0.1592 | 99.55% | 0.45% |
| LoRA (`mathy-smollm2-sft-lora-k0`) | 0 | 0.1751 | 0.1751 | 96.82% | 3.18% |
| **LoRA (`mathy-smollm2-sft-lora-k1`)** | **1** | **0.1820** | **0.1820** | **99.70%** | **0.30%** |
| LoRA (`mathy-smollm2-sft-lora-k3`) | 3 | 0.1774 | 0.1774 | **100.00%** | **0.00%** |
| **GRPO/DAPO LoRA k=0** (`final/`, Inspect greedy `hf/`) | **0** | **0.2092** (`20.85%` tag-strict) | — | **96.6%** | — |
| GRPO/DAPO LoRA k=1 | 1 | *in flight* | — | — |

_Auto-synced from verified `results_*.json` · seeds [7, 42, 1234]_

<!-- /AUTO:GSM8K_SCORES -->

<!-- AUTO:FT_LORA_K0_EVAL0 -->

### Final score — SFT LoRA train-k=0 · GSM8K test · **eval-k=0** × 3 seeds

| Field | Value |
| --- | --- |
| Model | `outputs/sft-gemma-lora-gsm8k-full-k0/final` |
| Test set | full GSM8K test **n=1319** |
| Train few-shot | **k=0** (seed 7) |
| Eval shots | **k=0** |
| max_length | 512 |
| Seeds | 7, 42, 1234 |
| Decode | greedy · batch=32 · max_gen=1024 |
| **strict** | **0.0462±0.0000** |
| **flex** | **0.0288±0.0000** |
| Per-seed strict | {'7': 0.04624715693707354, '42': 0.04624715693707354, '1234': 0.04624715693707354} |
| Per-seed flex | {'7': 0.02880970432145565, '42': 0.02880970432145565, '1234': 0.02880970432145565} |
| Eval root | `outputs/lm_eval/mathy-gemma-sft-lora-k0-gsm8k-k0-3seeds` |

_Scores only — format rates are in the response-format table above._

<!-- /AUTO:FT_LORA_K0_EVAL0 -->


<!-- AUTO:FT_LORA_K1_EVAL1 -->

### Final score — SFT LoRA train-k=1 · GSM8K test · **eval-k=1** × 3 seeds

| Field | Value |
| --- | --- |
| Model | `outputs/sft-gemma-lora-gsm8k-full-k1/final` |
| Test set | full GSM8K test **n=1319** |
| Train few-shot | **k=1** (seed 7) |
| Eval shots | **k=1** |
| max_length | 1024 |
| Seeds | 7, 42, 1234 |
| Decode | greedy · batch=32 · max_gen=1024 |
| **strict** | **0.1112±0.0022** |
| **flex** | **0.0662±0.0016** |
| Per-seed strict | {'7': 0.10993176648976498, '42': 0.10993176648976498, '1234': 0.11372251705837756} |
| Per-seed flex | {'7': 0.0667172100075815, '42': 0.06444275966641395, '1234': 0.06747536012130402} |
| Eval root | `outputs/lm_eval/mathy-gemma-sft-lora-k1-gsm8k-k1-3seeds` |

_Scores only — format rates are in the response-format table above._

<!-- /AUTO:FT_LORA_K1_EVAL1 -->


<!-- AUTO:FT_LORA_K3_EVAL3 -->

### Final score — SFT LoRA train-k=3 · GSM8K test · **eval-k=3** × 3 seeds

| Field | Value |
| --- | --- |
| Model | `outputs/sft-gemma-lora-gsm8k-full-k3/final` |
| Test set | full GSM8K test **n=1319** |
| Train few-shot | **k=3** (seed 7) |
| Eval shots | **k=3** |
| max_length | 2048 |
| Seeds | 7, 42, 1234 |
| Decode | greedy · batch=32 · max_gen=1024 |
| **strict** | **0.1001±0.0015** |
| **flex** | **0.0200±0.0024** |
| Per-seed strict | {'7': 0.10007581501137225, '42': 0.09855951478392722, '1234': 0.10159211523881728} |
| Per-seed flex | {'7': 0.018953752843062926, '42': 0.022744503411675512, '1234': 0.01819560272934041} |
| Eval root | `outputs/lm_eval/mathy-gemma-sft-lora-k3-gsm8k-k3-3seeds` |

_Scores only — format rates are in the response-format table above._

<!-- /AUTO:FT_LORA_K3_EVAL3 -->


<!-- AUTO:FT_FULL_K0_EVAL0 -->

### Final score — SFT full-FT train-k=0 · GSM8K test · **eval-k=0** × 3 seeds

| Field | Value |
| --- | --- |
| Model | `outputs/sft-gemma-gsm8k-full-k0/final` |
| Test set | full GSM8K test **n=1319** |
| Train few-shot | **k=0** (seed 7) |
| Eval shots | **k=0** |
| max_length | 512 |
| Seeds | 7, 42, 1234 |
| Decode | greedy · batch=32 · max_gen=1024 |
| **strict** | **0.0660±0.0000** |
| **flex** | **0.0667±0.0000** |
| Per-seed strict | {'7': 0.06595905989385899, '42': 0.06595905989385899, '1234': 0.06595905989385899} |
| Per-seed flex | {'7': 0.0667172100075815, '42': 0.0667172100075815, '1234': 0.0667172100075815} |
| Eval root | `outputs/lm_eval/mathy-gemma-sft-full-k0-gsm8k-k0-3seeds` |

_Scores only — format rates are in the response-format table above._

<!-- /AUTO:FT_FULL_K0_EVAL0 -->


<!-- AUTO:FT_FULL_K1_EVAL1 -->

### Final score — SFT full-FT train-k=1 · GSM8K test · **eval-k=1** × 3 seeds

| Field | Value |
| --- | --- |
| Model | `outputs/sft-gemma-gsm8k-full-k1/final` |
| Test set | full GSM8K test **n=1319** |
| Train few-shot | **k=1** (seed 7) |
| Eval shots | **k=1** |
| max_length | 1024 |
| Seeds | 7, 42, 1234 |
| Decode | greedy · batch=32 · max_gen=1024 |
| **strict** | **0.1064±0.0063** |
| **flex** | **0.1066±0.0064** |
| Per-seed strict | {'7': 0.11144806671721001, '42': 0.10841546626231995, '1234': 0.09931766489764973} |
| Per-seed flex | {'7': 0.11144806671721001, '42': 0.10917361637604246, '1234': 0.09931766489764973} |
| Eval root | `outputs/lm_eval/mathy-gemma-sft-full-k1-gsm8k-k1-3seeds` |

_Scores only — format rates are in the response-format table above._

<!-- /AUTO:FT_FULL_K1_EVAL1 -->


<!-- AUTO:FT_FULL_K3_EVAL3 -->

### Final score — SFT full-FT train-k=3 · GSM8K test · **eval-k=3** × 3 seeds

| Field | Value |
| --- | --- |
| Model | `outputs/sft-gemma-gsm8k-full-k3/final` |
| Test set | full GSM8K test **n=1319** |
| Train few-shot | **k=3** (seed 7) |
| Eval shots | **k=3** |
| max_length | 2048 |
| Seeds | 7, 42, 1234 |
| Decode | greedy · batch=32 · max_gen=1024 |
| **strict** | **0.0983±0.0022** |
| **flex** | **0.0983±0.0022** |
| Per-seed strict | {'7': 0.09704321455648218, '42': 0.09704321455648218, '1234': 0.10083396512509477} |
| Per-seed flex | {'7': 0.09704321455648218, '42': 0.09704321455648218, '1234': 0.10083396512509477} |
| Eval root | `outputs/lm_eval/mathy-gemma-sft-full-k3-gsm8k-k3-3seeds` |

_Scores only — format rates are in the response-format table above._

<!-- /AUTO:FT_FULL_K3_EVAL3 -->


<!-- AUTO:GSM8K_FORMAT_RATES -->

### Response format rates (k=0 / k=1 / k=3)

One column per finished evaluation that has `answers_gsm8k.json`. Round-1 full fine-tune / LoRA use **k=0**; k-shot runs use their eval-k.

| Pattern | Base k=0 | Base k=1 | Base k=3 | full-FT @512 k=0 | LoRA @512 k=0 | full-FT k=0 | full-FT k=1 | LoRA k=1 | LoRA k=3 | GRPO-full k=0 | GRPO-LoRA k=0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both `<reasoning>`…`</reasoning>` | — | — | — | 97.4±0.0% | 96.6±0.0% | 97.4±0.0% | 99.2±0.2% | 99.0±0.3% | 99.9±0.1% | — | — |
| Both `<answer>`…`</answer>` | — | — | — | 97.4±0.0% | 96.6±0.0% | 97.4±0.0% | 99.2±0.2% | 99.0±0.3% | 99.9±0.1% | — | — |
| Proper format (reasoning **and** answer tags) | — | — | — | 97.4±0.0% | 96.6±0.0% | 97.4±0.0% | 99.2±0.2% | 99.0±0.3% | 99.9±0.1% | — | — |
| No tags, step-by-step prose | — | — | — | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | — | — |
| Opened but never closed | — | — | — | 2.6±0.0% | 3.4±0.0% | 2.6±0.0% | 0.8±0.2% | 1.0±0.3% | 0.1±0.1% | — | — |
| Closed without opening | — | — | — | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | — | — |

_Auto-synced tag counts from `answers_gsm8k.json` · seeds [7, 42, 1234]_

<!-- /AUTO:GSM8K_FORMAT_RATES -->


### Run — SFT full-FT best ckpt · k=0 × 3 seeds

| Field | Value |
| --- | --- |
| Model | `outputs/sft-gsm8k-full-k0/final` (`packing=false`, `eff_bs=2`, 4 ep, `eval_loss=0.4668`) |
| Prompt | same GRPO-style system + question; **no demos** |
| Shots | k = **0** only |
| Seeds | 7, 42, 1234 (identical scores — no demos) |
| Decode | greedy · batch=32 · max_gen=1024 |
| Output | `outputs/lm_eval/mathy-sft-full-k0-gsm8k-k0-3seeds/` |
| Status | **Done** (`2026-12-19 08:37 IST`) |

**Scores (n=1319; per-seed + mean±std)**

| seed | flex | strict (`<answer>`) |
| ---: | ---: | ---: |
| 7 | 0.1653 | 0.1653 |
| 42 | 0.1653 | 0.1653 |
| 1234 | 0.1653 | 0.1653 |
| **mean±std** | **0.1653±0.0000** | **0.1653±0.0000** |

_Tag counts → AUTO FT tags table above._

**Read:** Full-FT at k=0 **beats base k=5** on strict (0.1653 vs 0.0882) with 97.4% proper tags — supports the thesis that SFT internalizes structure.

### Run — SFT LoRA best ckpt · k=0 × 3 seeds

| Field | Value |
| --- | --- |
| Model | `outputs/sft-lora-gsm8k-full/final` (Optuna best lr≈2.61e-4 · r=16 · α=128 · `packing=false` · `eff_bs=2` · 4 ep) |
| Prompt | same GRPO-style system + question; **no demos** |
| Shots | k = **0** only (Round-1 structure floor — not a k-sweep) |
| Seeds | 7, 42, 1234 (identical scores — no demos) |
| Decode | greedy · batch=32 · max_gen=1024 |
| Output | `outputs/lm_eval/mathy-sft-lora-gsm8k-k0-3seeds/` |
| Hub | [`mathy-sft-lora`](https://huggingface.co/YuvrajSingh9886/mathy-sft-lora) · [`lm_eval/…/mathy-sft-lora-gsm8k-k0-3seeds`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main/lm_eval/runs/mathy-sft-lora-gsm8k-k0-3seeds) |
| Status | **Done** (`2026-12-19 08:59 IST`) |

**Scores (n=1319; per-seed + mean±std)**

| seed | flex | strict (`<answer>`) |
| ---: | ---: | ---: |
| 7 | 0.1835 | 0.1835 |
| 42 | 0.1835 | 0.1835 |
| 1234 | 0.1835 | 0.1835 |
| **mean±std** | **0.1835±0.0000** | **0.1835±0.0000** |

_Tag counts → AUTO FT tags table above._

**Read:** LoRA k=0 **beats full-FT @512** on strict (0.1835 vs 0.1653) with matching tag quality (96.6% vs 97.4%).

### Reward-format checks

Same axes as `src/grpo/rewards.py`: flex / strict / proper tags. Numbers live in the **GSM8K scores comparison** and **response format rates** tables above — do not duplicate here.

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

## GRPO rewards: correctness + finer format partials

Rewards (`answer_reward` + `format_reward` in `src/grpo/rewards.py`), weighted in `configs/grpo.yaml` (`answer: [2.0]`, `format: [1.0, 0.4, 0.5, 0.1]`):

| Reward / metric | Rule / weights | Logged to Trackio | Status |
| --- | --- | --- | --- |
| `answer_reward` | `math-verify` (`parse` + `verify`) on `<answer>…</answer>` (else full text); `None` if gold unparseable (`weight=2.0`) | `rewards/answer_reward/{mean,std}`, `reward`, `reward_std` | implemented |
| `format_reward` (finer partials) | `+0.4` non-empty `<reasoning>…</reasoning>` + `+0.5` numeric inside `<answer>…</answer>`, or `0.1` for empty shell tags (`weight=1.0`, max `0.9`) | `rewards/format_reward/{mean,std}`, `format/{reasoning_tag,reasoning_content,answer_tag,answer_numeric}` | implemented |
| In-training `pass@1` & strict tag | Reuses `eval.tasks.gsm8k_passk.pass_at_k` on eval/train rollouts | `pass@1`, `answer/strict_tag` (`eval/`-prefixed during eval) | implemented |
| EOS-first → max-length hit | Check EOS (`ids[-1] in eos_ids` or `finish_reason == "stop"`) first; if not hit, flag `len >= max_completion_length` or `finish_reason == "length"` | `completions/eos_hit_rate`, `completions/length_hit_rate`, per-row `eos_hit`/`length_hit`/`completion_tokens` | implemented |

*(After first full GRPO run: paste train curves + EOS/length-hit rates + % of rollouts missing `<answer>`.)*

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
| Rollouts | `PipelinedGRPOTrainer` + `PrefetchRolloutFunc` → `vllm-metal` workers on `mini2`/`mini3` (`10.10.0.2:8080`, `10.10.0.3:8080`) |
| Sync | save LoRA → `rsync` → `/v1/load_lora_adapter` every `sync.every_steps: 20` (draining prefetch first) |
| `max_completion_length` | `512` (with EOS-first → `length_hit_rate` tracking) |
| `num_generations` | `4` train (`temperature=0.7, top_p=0.95`) · `1` in-train eval (`eval_temperature=0.0, eval_top_p=null`, `per_device_eval_batch_size=8`, `max_eval_samples=256` every `eval_steps=250`) |
| Final post-train eval | `evaluate_passk` (`lm_eval` `HFLM`) on full `1319` test using training `temperature`/`top_p`/`max_completion_length`, logging `lm_eval/{pass@1,pass@k,pass^k,correct_rate}` |
| Trackio lifecycle fix | `_ensure_trackio_open()` in `src/grpo/train.py` prevents `TrackioCallback` crash on post-train `evaluate()` / `lm_eval` logging after `on_train_end()` |
| Loss | `loss_type: grpo` (`beta: 0.01`, `learning_rate: 1.0e-5`, `num_train_epochs: 1`) |

### GRPO Experiment Log & Failure Analysis (SmolLM2 LoRA k=0)

- **Exp 1 — Initial 2-epoch run (profiled & stopped for cadence):** `lr=2.607e-4, beta=0.001, num_train_epochs=2 (7,472 steps), eval_steps=50` on full `1,319` test, `sync.every_steps=10`. First 20 steps averaged **`10.35 s/step`** (`7.25–11.7 s/it`):
  - Worker HTTP rollouts (`mini2`/`mini3`, overlapped via prefetch): `2.66–9.01 s/batch` (`207–364 tok/s`).
  - Trainer compute (`mini1`, `bs=2, grad_accum=4`): `2.43–6.88 s/step`.
  - Weight sync (`every_steps=10`): `4.43 s` + `~4.2 s` prefetch drain.
  - Stopped to switch to `num_train_epochs=1`, `eval_steps=250` (`max_eval_samples=256`), and `sync.every_steps=20` (saving ~15–20h of train + mid-train eval time).
- **Exp 2 — Failed (`lr=2.607e-4` collapse → `NaN` at step 360):** `lr=2.607e-4, beta=0.001, 1 ep (3,736 steps), eval_steps=250, max_eval_samples=256, sync.every_steps=20`. Crashed at **`360/3736`** with `400 Bad Request: Out of range float values are not JSON compliant: nan` from `mini2`/`mini3`.
  - **Root cause:** reusing SFT's `2.607e-4` LR for GRPO (~10–25× too high) caused exponential KL blow-up (`exp(ref - cur)` in TRL's KL estimator) and `NaN` LoRA weights.
  - **Step-250 eval (already collapsed):** `eval_kl = 4.016e+11`, `eval_pass@1 = 0.0078` (down from `0.1835` SFT), `eval_format/reasoning_tag = 0%` (down from `96.6%`), `eval_completions/length_hit_rate = 100%` (`512` tokens).
  - **Steps 335–360:** `kl` escalated `4.9e9 → 3.9e14 → 2.5e23 → NaN`, `grad_norm` turned `nan`, and all **`448`** tensors in `adapter_latest/adapter_model.safetensors` became non-finite; step-360 weight sync pushed those `NaN` weights to `mini2`/`mini3`.
- **Exp 3 — Lower LR + KL anchor (stopped at ~`2565/3736` to test `beta=0.0`):** `lr=1.0e-5, beta=0.01, 1 ep (3,736 steps), eval_steps=250/256, sync.every_steps=20`. Completely stable (`eval_kl = 0.0023–0.0043`); eval trajectory: `0.2148` (250) → `0.2344` (500/750) → `0.2266` (1000) → `0.2188` (1250/1500) → **`0.2422`** (1750 peak) → `0.2266` (2000) → `0.2305` (2250) → `0.2383` (2500, `eval_reward=1.366`, `format_tag=0.988`). Stopped to ablate KL-free (`beta=0.0`) + faster every-step sync.
- **Exp 4 — No-KL + async every-step sync (`~694/3736`, superseded by full 4/4 DAPO):** `beta=0.0, sync.every_steps=1, max_staleness=16`. Removed KL penalty + reference logprobs (`eval_runtime` dropped **`~255s → ~176s`**; step 250 `0.2383`, step 500 `0.2266`, `staleness=1–2`). Stopped to launch full 4/4 DAPO + HTTPS sync + direct snapshot.
- **Exp 5 — Switched GRPO → Full 4/4 DAPO + HTTPS sync + fast snapshot (`2026-12-20 05:50 IST`, stopped at ~`118/3736`):** **`48.9%` (`46/94`) of Exp 4 batches had `frac_reward_zero_std = 1.0` (zero advantage / zero gradient)**, so we switched from GRPO to full 4/4 DAPO (`loss_type=dapo, beta=0.0, epsilon=0.2/0.28, mask_truncated_completions=true, overlong_buffer=128, dynamic_sampling=true (prime-rl), transport=https, every_steps=1, max_staleness=16, log_completions_every_steps=10`, `G=4, bs=2, ga=4`). Early steps hit `frac_reward_zero_std=0` (`kept=2/2`, `dynamic_filter_rate=0.5–0.6`, `backfill_rounds=1–3`). Stopped to scale `num_generations` `4 → 8`.
- **Exp 6 — DAPO `G=8, bs=2, ga=16` (stopped at ~`3/1868`):** Scaled group size `4 → 8` (`4` prompts / `32` seqs/step; drops `0/G` chance at 20% acc from `~41% → ~17%`). Stopped quickly after `mini1` VRAM check showed `bs=4` fits with `0` swap.
- **Exp 7 — DAPO `G=8, bs=4, ga=8` (`2026-12-20 06:24 IST`, stopped at `1190/1868`):** `4` prompts / `32` seqs/step (`1,868` steps/epoch, `eval_steps=125`, `max_eval_samples=256`, `max_backfill_rounds=2`). `0.00M` swap, `0` errors/NaNs, `policy_staleness=1–2`. Filtered train `ans_mean` climbed `0.3134` (`1–200`) → `0.3638` (`601–800`) → `0.3525` (`1001–1168`, `dyn_filt≈0.40–0.43`, `fmt_mean≈0.897`, `len_hit=0.2%`). Unfiltered eval (`n=256`): `0.2148` (`125`) → `0.2070` (`250`) → `0.2461` (`375`) → `0.2500` (`500`) → `0.2500` (`625`) → `0.2617` (`750`, `100%` fmt/EOS) → **`0.2812`** (`875` peak) → `0.2422` (`1000`) → `0.2578` (`1125`, `100%` fmt/EOS, `0%` len-hit). Stopped to raise `ga: 8 → 32` (`P: 4 → 16` prompts/step) for cleaner gradients and fewer steps/epoch.
- **Exp 8 — DAPO `G=8, bs=4, ga=32` (`2026-12-20 18:01 IST`, stopped at ~`30/467`):** Same `lr=1e-5`, `beta=0.0`, full 4/4 DAPO, and `dynamic_sampling` (`max_backfill_rounds=2`), scaling `ga: 8 → 32` (`P=16` unique prompts / `128` seqs/step, `467` steps/epoch, `eval_steps=50`, `log_completions_every_steps=5`). First run on the refactored `src/grpo/{helpers,logging,rewards,workers/rollouts}` layout (`0.00M` swap, `staleness=0–1`, `pass@1` noise tightened to `0.219–0.422`, rollout `414 tok/s`). Stopped early to disable `overlong_reward` (`overlong_buffer=0`) and gate `pass@1`/`answer/strict_tag` logging to eval-only. Profile also showed TRL pads the full `128`-seq batch to `max_len=512` (~`86%` of steps), inflating step wall to `~192–200s/it` (`step_time≈89s` + `_prepare_inputs≈103s`).
- **Exp 9 — DAPO `G=8, bs=4, ga=32`, no overlong, eval-only `pass@1` (`2026-12-20 19:35 IST`, stopped at `29/467`):** Identical to Exp 8 except `overlong_buffer=0, overlong_penalty_factor=0.0` (reward = `2.0 * answer + 1.0 * format`, range `0.0–2.9`) and `pass@1`/`answer/strict_tag` logged on eval batches only (`189.77s/it`, `0.00M` swap, `0` errors). Stopped and artifacts/Trackio DB removed.
- **Exp 10 — Colab L4 Unsloth + colocated vLLM smoke through step `50` (`2026-12-20 23:38–00:22 IST`, done & cleaned):** Ported pipeline to `notebooks/grpo_dapo_unsloth_colab.ipynb` (`bf16`, merge SFT LoRA → fresh `r=16, α=128` GRPO LoRA, `lora_dropout=0.0`, `bs=16, ga=8` → `128` seqs / `P=16`, `vllm_mem=0.50`, WandB tracking, Google Drive persistence). **Speedup: `6.62s/step` steady-state (`~29×` faster than Mac Minis' `189s/step`)**, peak VRAM **`11.74 / 23.0 GB`**, `rollout_kl_k3=0.00022`, `zero_advantage_rows_skipped≈50%`, `0` errors/NaNs, `14.9 min` total (`~7.4 min` train + `~7.3 min` full-test `k=8` eval). Step-50 full-test `k=8` eval (`1,319 × 8 = 10,552` samples, `3,692 tok/s`): **`pass@1=0.1490`**, **`strict_tag=0.1489`**, **`pass@8=0.4367`**, **`pass^8=0.0190`**, `format=0.8938`. WandB: `https://forge.coreweave.com/wandb/rentio/mathy-smollm2-grpo-lora/runs/dcha9tpu`. Smoke artifacts deleted to start clean Exp 11.
- **Exp 11 — Clean full-epoch Colab L4 Unsloth + vLLM (`2026-12-21 00:44 IST`, in flight from step `0`):** Executed directly from `notebooks/grpo_dapo_unsloth_colab.ipynb` via `jupyter nbconvert --execute` (`1fdec01`) with `max_num_seqs=128`, `GroupedWandbCallback` (splits WandB into `train_rewards/`, `train_completions/`, `train_sampling/`, `train_clip_ratio/`, `train_optimization/`, `train_system/`, `eval_accuracy/`, etc.), `final_metrics.json` eval capture, `.env` + `eval_tasks/gsm8k.yaml` on Drive, `eval_steps=50` full-test `k=8`, final `inspect_ai` + `lm-eval` greedy `pass@1`, and `PUSH_TO_HUB=true`.
- **Takeaway:** LoRA geometry (`r=16, α=128`) can match SFT→GRPO, **but RL/GRPO LR must be ~10–25× lower than SFT LR**. Always watch `kl`/`entropy`, `eval_format/reasoning_tag`, and `eval_completions/length_hit_rate` at the first eval checkpoint to catch policy collapse early.

### Pipeline & Algorithm Improvements (`2026-12-20` — What / Why / How)

| Improvement | What | Why | How |
| --- | --- | --- | --- |
| **No-KL + full 4/4 DAPO** | Switched `grpo` → `dapo` (`beta=0.0`, `epsilon=0.2/0.28`, `mask_truncated_completions=true`, `overlong_buffer=128`, `overlong_penalty_factor=1.0`); all args exposed in `configs/grpo.yaml`. | Eliminates reference-model KL compute (`eval_runtime` **`255s → 176s`**), applies Clip-Higher + token-level loss, and penalizes near-512 rambling completions instead of hard truncation cliffs. | Forwarded DAPO args to TRL `GRPOConfig` in `src/grpo/train.py`; added `overlong_reward` / `score_overlong_length` in `src/grpo/rewards.py`. |
| **Dynamic sampling (`prime-rl` pattern)** | Pre-batch zero-advantage group filter (`std <= 1e-6`) with `constant_batch_size=true` backfill (`max_backfill_rounds=3`). | `48.9%` (`46/94`) of prior batches had `frac_reward_zero_std=1.0` (zero gradient); filtering keeps trainer updates informative (`5/5` initial steps non-zero). | New `src/grpo/workers/dynamic_filter.py` hooked in `PipelinedGRPOTrainer._generate_and_score_completions`; caches winning rollouts in `PrefetchRolloutFunc.stage_cached_rollout` to avoid duplicate worker calls. Logs `completions/dynamic_filter_rate` + `system/dynamic_*`. |
| **Every-step HTTPS versioned sync** | Replaced sequential SSH/`rsync` (`3.91–4.00s`) with in-process TLS file server + worker pull agents over Thunderbolt (`10.10.0.x`), `keep_versions=3`, `max_staleness=16`. | Old sync wasted ~95% of time on SSH/rsync framing & discarded prefetch on sync steps. HTTPS streams raw bytes directly over Thunderbolt (**`0.072–0.168s`** background, **`0.025–0.064s`** idle vLLM swap, **`staleness=0–2`**). | Split into `src/grpo/workers/{tls,versions,https_server,https_agent,ssh_sync,adapter_https,sync}.py`. Trainer (`10.10.0.1:8090`) serves `adapters/v{step}/` with SHA-256 manifest; pure-stdlib agents on `mini2`/`mini3` (`:8091`) verify SHA-256, rename atomically, and prune remotely; swaps only happen when workers are idle. |
| **Direct LoRA snapshot** | Replaced per-step `peft.save_pretrained()` with direct `named_parameters()` CPU copy + background `safetensors.save_file`. | `save_pretrained()` triggered HF Hub `config.json` lookups every step (`0.65s/step`). Direct snapshot cuts trainer pause to **`0.084–0.087s`** (7.7× faster, zero `LlamaConfig` spam). | `snapshot_lora_state_dict` + `write_adapter_version` in `src/grpo/workers/versions.py`; caches `adapter_config.json` once at init. Lazy `safetensors` import keeps worker agents pure stdlib. |
| **Trackio Trace enrichment & throttling** | Populated Trace `LATENCY`, `worker`, `model`, `usage` (`prompt/completion/total_tokens`); throttled train tables/traces to `log_completions_every_steps=10`. | Trackio Traces showed `—` for latency/usage, and serializing `pandas` tables + 8 Traces every single step bloated the `~3.5s` step residual. | Popped `rollout_latency_ms`/`rollout_worker`/`rollout_model`/`policy_version`/`policy_staleness` in `src/grpo/trackio_rollouts.py`; scalars stay at `logging_steps=1` and eval tables always log. |
| **Worker concurrency check** | Benchmarked `4× parallel n=1` vs `1× batched n=4` on `mini2` (`max_tokens=128`). | Verify whether grouping identical prompts cuts prefill latency. | `2.017s` (`253.8 tok/s`) vs `2.010s` (`254.7 tok/s`) — `vllm-metal` already batches all 4 requests concurrently; kept current fan-out. |

---

## Methodological mistakes & lessons learned (SFT → GRPO)

### 2026-12-28 — Incorrect SFT adapter initialization in Colab GRPO

- **Mistake (assistant implementation choice):** merged the SFT LoRA into the base and added a fresh rank-16 GRPO adapter without asking. The intended experiment continues training the existing SFT rank-16 adapter.
- **Effect:** the initial inference policy can match SFT, but the trainable parameterization differs. Two additive rank-16 updates can have combined rank up to 32 per targeted matrix, versus one rank-16 update when continuing the existing adapter. The original setup therefore was not a same-adapter continuation.
- **Correction:** `unsloth-colab` commit `35194d1` loads the SFT adapter repository directly with Unsloth, removes the initial merge and `get_peft_model` call, and starts a new GRPO optimizer at `lr=1e-5`. It checks adapter checkpoint tensor equality (after dtype conversion), one adapter, rank/alpha/dropout, and that only LoRA parameters are trainable. Final export merging remains allowed after training.
- **Preserved adapter settings:** `r=16`, `alpha=128`, `dropout=0.05`, same attention/MLP target projections. No GPU smoke has yet validated this loading path; do not report it as tested training.
- **Dropout clarification:** the earlier statement that Unsloth requires zero dropout to work was too broad. Nonzero dropout is supported, though some fused LoRA paths require zero or depend on version-specific dropout support. Changing dropout from 0.05 to 0 changes training regularization, not the saved A/B tensors, adapter rank, or deterministic evaluation policy at the moment of the change. It can change subsequent gradients and learned weights. Do not silently change it for speed.
- **Process:** discuss changes to adapter parameterization or training hyperparameters first. Always run a small GPU smoke (5 steps, early small Inspect eval, checkpoint, post-eval training, readable Trackio tables, and mounted-Drive output verification) before a full paid run. Preserve `MyDrive/posttrain/outputs/<RUN_NAME>/`; do not replace it with flat snapshot archives. The erroneous run was stopped; full rerun is pending Drive authorization and smoke validation.
- **References:** [Unsloth dropout guidance](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide), [adapter-continuation correction](https://github.com/YuvrajSingh-mist/Paper-Replications-and-Experiments/commit/35194d1).



Audit of completed SFT runs (`2026-12-18`) caught three comparability confounds that we are fixing before/during GRPO:

1. **Not keeping LoRA `(r, α)` fixed across SFT arms:** Optuna picked `r=8, α=128` (`lr=1.570e-4`) for `sft-gemma-lora-gsm8k-full-k0`, whereas every other LoRA arm (`SmolLM2 k=0/1/3`, `Gemma k=1/3`) used `r=16, α=128` (`lr=2.607e-4`). Varying `(r, α)` changes both adapter capacity and `α/r` scaling (`16` vs `8`). Future LoRA arms (including GRPO) lock `r=16, α=128`.
2. **`SmolLM2 LoRA k=1` invalid initial run:** `outputs/handoff/sft_lora_k1_train.yaml` mistakenly trained on `HuggingFaceTB/SmolLM-360M-Instruct` (**v1**, not `SmolLM2-360M-Instruct`) for only **1 epoch** (`max_eval_samples=256`, `bf16=false`), causing its `0.1069` score vs `0.17–0.18` for other SmolLM2 arms.
3. **Not holding effective batch size (`eff_bs`) & `packing` constant across `k`:** SmolLM2 `k=0` runs used `eff_bs=4` (full-FT: `bs=2, ga=2, packing=true`; LoRA: `bs=4, ga=1, packing=false`), whereas `k=1/3` and Gemma runs used `eff_bs=2` (`bs=1, ga=2, packing=false`). Only `per_device_train_batch_size` needs to shrink for longer prompts; `gradient_accumulation_steps` should hold `eff_bs` constant.
4. **Corrective re-runs launched (`2026-12-18`, queued with full `n=1319` × 3-seed `lm_eval` → `WORKLOG.md` → replacing Hub instances):**
   - `mini2`: **SmolLM2 LoRA k=1** (`SmolLM2-360M-Instruct`, 4 epochs, `r=16, α=128, lr=2.607e-4`, `DTYPE=float16` eval)
   - `mini3`: **Gemma LoRA k=0** (`gemma-3-270m-it`, 4 epochs, `r=16, α=128, lr=2.607e-4`, `DTYPE=bfloat16` eval)

---

## Where this leaves us

**Done**

- [x] Repo layout: SFT + GRPO + lm-eval on Mac Minis · Hub brand **Mathy** (`sft/full-k0`, `sft/lora-k0`, `grpo/full-k0`, `grpo/lora-k0`)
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
- [x] Round-1 full-FT + LoRA @512 · k=0 eval · Hub
- [x] full-FT k=3 · Optuna → train → eval@3 · Hub (`mathy-sft-k3`) · tags synced
- [ ] full-FT k=1 · train → eval@1 → Hub → LoRA-k1 Optuna→train→eval
- [ ] LoRA k=3 · Optuna → train → eval@3 → Hub
- [x] k=2/k=4/k=5 FT arms cancelled or wiped (baselines kept)
- [ ] GRPO full / GRPO LoRA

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
| `outputs/sft-gsm8k-full-k3/` + `…/mathy-sft-full-k3-gsm8k-k3-3seeds/` | SFT+eval | full-FT k=3 | **done** — strict 0.166±0.002 / tags 99.6% |
| `outputs/sft-gsm8k-full-k1/` | SFT | full-FT k=1 | **in flight** (mini1) |
| — | GRPO | post-SFT | first correctness+format | not started |

---

## Changelog (milestones)

Full day-by-day noise lived here; trimmed 2026-12-14. Score/tag tables above are the source of truth.

| Date | Milestone |
| --- | --- |
| 2026-12-11 | SmolLM2 baseline k×seed; Optuna Round-1; Trackio |
| 2026-12-12 | full-FT @512 + LoRA Optuna/train; Hub brand **Mathy** |
| 2026-12-13 | k=0 evals; thesis locked (SFT teaches tags → GRPO for math); k-shot FT arms |
| 2026-12-13 | AUTO scores + **FT tags** table; `sync_worklog.py scores` |
| 2026-12-14 | full-FT k=3 done (strict 0.166); k=1 train + LoRA-k3 Optuna live |
| 2026-12-14 | Chains refresh scores **and tag counts** after every FT/LoRA eval; README rewrite |
| 2026-12-18 | GRPO pipeline upgrades (pipelined rollouts, finer format partials + Trackio scalars, greedy in-train eval, `pass@1`/`pass@k`/`pass^k`, EOS-first → `length_hit_rate`, W&B-style Trackio chart sections); re-running SmolLM2 LoRA k=1 (`mini2`) & Gemma LoRA k=0 `r=16 α=128` (`mini3`) |
| 2026-12-19 | Completed Gemma LoRA k=0 `r=16 α=128` (`0.0462`), SmolLM2 LoRA k=1 (`0.1676±0.0027`, 99.0% tags), SmolLM2 Full-FT k=0 `packing=false eff_bs=2` (`0.1653`, 97.4% tags), SmolLM2 LoRA k=0 `packing=false eff_bs=2` (`0.1835`, 96.6% tags); all Hub repos & `Mathy` dataset updated |
| 2026-12-19 | Renamed SmolLM2 Hub repos to `mathy-smollm2-*` + namespaced `Mathy` dataset (`smollm2-*`/`gemma-*`); profiled GRPO (`10.35 s/step`); diagnosed `lr=2.607e-4` KL explosion/NaN crash at step `360/3736`; relaunched SmolLM2 LoRA GRPO k=0 with `lr=1.0e-5, beta=0.01` (`1 ep`, `eval_steps=250/256`, `sync.every_steps=20`) |
| 2026-12-20 | Added `-k0` suffix to full-FT HF repos (`mathy-{smollm2,gemma}-sft-k0`) & filled all 12 Mathy HF model cards; added Trackio Trace latency/worker/usage + `log_completions_every_steps=10`; modularized sync into HTTPS versioned server + pure-stdlib worker agents (`0.07–0.17s` bg sync, `0.025–0.064s` swap) + direct LoRA snapshot (`0.085s`); switched GRPO → full 4/4 DAPO (Exp 5: `48.9%` zero-advantage batches in Exp 4); Exp 7 (`G=8, bs=4, ga=8`) peaked at **`0.2812`** (`step 875`, `100%` fmt/EOS); refactored `src/grpo/` into clean subpackages (`helpers/`, `logging/`, `rewards/`, `workers/rollouts/`); launched Exp 8 (`G=8, bs=4, ga=32`, `P=16` prompts/step, `467` steps/ep) |
| 2026-12-21 | Simplified `src/eval/` (`lm-eval` + `inspect_ai`, deleted `run.py`/`artifacts.py`) and consolidated `src/grpo/workers/` (`17 → 5` files, pure-stdlib `adapter_https`); created branch `unsloth-colab` with self-contained `notebooks/grpo_dapo_unsloth_colab.ipynb` (Unsloth + colocated vLLM + Drive layout + `.env` loader + WandB `GroupedWandbCallback` + `k=8` train eval + final `inspect_ai`/`lm-eval` `pass@1`); verified **Exp 10** on Colab L4 (`6.62s/step`, **`~29×` faster** than Mac Minis, `11.74 GB` VRAM, step-50 `pass@1=0.1490 / pass@8=0.4367 / pass^8=0.0190`); wiped smoke artifacts and launched clean full-epoch **Exp 11** via `jupyter nbconvert --execute` |


### Eval & `k=1` pipeline decisions (`2026-12-29`, `unsloth-colab` `b4f4a8a`)
- **All rollouts & evals on `unsloth_live` (colocated vLLM):** train, mid-run eval, final greedy `pass@1`, and final `k=8` (`pass@1`, `pass@8`, `pass^8`, `strict_tag`) all hot-swap LoRA tensors into the same vLLM engine (`merged_16bit/` saved right after).
- **Live `vllm/` vs `hf/` parity check (`k=0`, `n=1,319`):** `k=8` ran in **`5.2 min` vs `~110 min` (`21×` faster)** with matching scores (`pass@1: 0.1446 vs 0.1454`, `pass@8: 0.4344 vs 0.4337`, `pass^8: 0.0212 vs 0.0159`; greedy `0.2168 vs 0.2092`). Caught & fixed `openai>=3.4.0` and `vllm/{dir}` CLI arg.
- **Dropped catch-up `trainer.evaluate()`:** removed duplicate step-934 eval call from `train` cell (final `eval` cell covers it).
- **`math-verify` vs strict regex (`k=0`, `n=1,319`):** **`99.92%` exact agreement** (`275` both C, `1,043` both I, `1` `math-verify`-only `NO_TAG`, `0` regex-only). SFT `lm-eval` scores do **not** need re-eval.
- **EOS truncation (`k=0`):** **`99.23%` hit EOS** cleanly under `512` (mean `0.77%` clipped, avg len `136.7` tok).
- **Lengths matching SFT:** `MAX_COMPLETION_LENGTH=512` for all `k`; `MAX_SEQ_LENGTH=1024` for `k=1` (`512+512`); **`MAX_EVAL_TOKENS=1024`** for **all** evals across all `k` (vLLM `max_seq_length=1536`).
- **Simple, paired seeding (no multi-seed loops):** train uses `FEWSHOT_SEED=7` (exact match to SFT `k=1` demos); mid-run eval uses `FEWSHOT_SEED=7` + `EVAL_SEED=42` (`epoch=0..7`); final eval uses **`EVAL_FEWSHOT_SEED=42`** for **1** greedy pass + **1** `Epochs(8)` pass (`EVAL_SEED=42`, `epoch=0..7`).

### GRPO/DAPO `k=1` Results (`2026-12-30`, `unsloth-colab` `a1fafed`)
- **Run:** `smollm2-grpo-dapo-k1-lr1e-5-bs16-ga4-g8-drop005-seed42-20261229T142333Z` (`934/934` steps, `1.0` ep, `train_loss=0.0828`, peak VRAM `12.33 GB`, **`99.52%` EOS hit rate**). Resumed seamlessly across Colab A100/L4 preemptions using `checkpoint-50..900` + safe SQLite Trackio DB backup (`RESUME_FROM_CHECKPOINT=True` committed as `a1fafed`).
- **Final evals (`unsloth_live`, `EVAL_FEWSHOT_SEED=42`, `EVAL_SEED=42`, `max_tokens=1024`, `n=1,319`):**
  - **Greedy (`T=0.0`):** `pass@1 = 0.1903` (`strict_tag = 0.1903`, `100.0%` exact tag compliance).
  - **Sampled `k=8` (`T=0.7`):** `pass@1 = 0.1762` (`strict_tag = 0.1759`), `pass@8 = 0.4640`, `pass^8 = 0.0296` *(vs `k=0` sampled: `+3.08 pts pass@1`, `+3.03 pts pass@8`, nearly `2× pass^8`)*.
- **Mid-run peaks (`FEWSHOT_SEED=7`, `k=8`, `n=1,319`):** `step-650` `pass@1=0.1721`, `step-900` `pass@8=0.4776`, `step-934` `pass^8=0.0318`.
- **Hub:** [`mathy-smollm2-grpo-lora-k1`](https://huggingface.co/YuvrajSingh9886/mathy-smollm2-grpo-lora-k1) · [`Mathy/grpo/smollm2-lora-k1`](https://huggingface.co/datasets/YuvrajSingh9886/Mathy/tree/main/grpo/smollm2-lora-k1) (deduped `metrics.jsonl` `934` rows, all `.eval`s, logs, `trackio_data/`).

### `k=3` Launch & Concurrency Benchmark (`2026-12-30`, `unsloth-colab` `ba514d0`)
- **L4 `max_connections` sweep (`PROMPT_TOK_LEN=792`, `max_model_len=2560`, `gpu_mem_util=0.55`, `max_tokens=1024`, `N=512`):** `64 → 7.17s (6,699 tok/s)`, `128 → 7.21s (6,278 tok/s)`, **`256 → 4.62s (10,049 tok/s, 1.55×)`**, `512 → 4.94s (9,431 tok/s)`. Locked **`EVAL_MAX_CONNECTIONS=256`** while keeping eval schedule/setup identical.
- **Prompt fit (`n=7,473`, `seed=7`):** `k=3` mean `747.9`, p95 `962`, p99 `1,083`, max `1,372` (`0` > `1,536`). Locked `MAX_PROMPT_LENGTH=1536`, `MAX_COMPLETION_LENGTH=512`, `MAX_SEQ_LENGTH=2048` (matches SFT `k=3`), `MAX_EVAL_TOKENS=1024` (vLLM `max_seq_length=2560`).
- **Launched:** `smollm2-grpo-dapo-k3-lr1e-5-bs16-ga4-g8-drop005-seed42-20261230T034000Z` continuing `YuvrajSingh9886/mathy-smollm2-sft-lora-k3` → `YuvrajSingh9886/mathy-smollm2-grpo-lora-k3`.

### SFT Overfitting Diagnostic — SmolLM2 vs Gemma (`2026-12-31`)
Stopped SmolLM2 `k=3` GRPO/DAPO at step `7` after `train` reward hit **`0.9834`** vs **`0.1706`** on `test` (`frac_reward_zero_std=0.8857`, `dynamic_filter_rate=0.8786`, loss collapsed to `0.0006`). Cause: static `random.Random(f"{seed}:{i}")` prefix reused across all 4 epochs + epoch 4 saved as `final/` (even after `eval_loss` rose `0.2427 → 0.2635`).

| Arm | `k` | `train_loss` | `eval_loss` | Gap (`eval − train`) | `eval_entropy` | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| SmolLM2 LoRA | 0 | `0.3069` | `0.4247` | `+0.1178` | `0.3706` | Healthy |
| SmolLM2 LoRA | 1 | `0.1869` | `0.3261` | `+0.1392` | `0.2050` | Healthy |
| SmolLM2 LoRA | 3 | **`0.0132`** | `0.2427 → 0.2635` | **`+0.2503`** | **`0.0315`** | **Memorized** |
| **Gemma LoRA** | 0 | `0.4828` | `0.5205` | `+0.0377` | `0.3931` | Healthy |
| **Gemma LoRA** | 1 | `0.3344` | `0.4003` | `+0.0659` | `0.2240` | Healthy |
| **Gemma LoRA** | 3 | **`0.2257`** | **`0.2721`** | **`+0.0464`** | **`0.0981`** | **Healthy** |
| Gemma Full-FT | 0 | `0.2296` | `0.6710` | **`+0.4414`** | `0.5259` | Overfit |
| Gemma Full-FT | 1 | `0.1881` | `0.3590` | `+0.1709` | `0.1979` | Mild overfit |
| Gemma Full-FT | 3 | **`0.0285`** | `0.2652` | **`+0.2367`** | **`0.0606`** | **Memorized** |

- **Future SFT fix:** rotate demos deterministically per `(epoch, row)` (e.g. `f"{seed}:{epoch}:{i}"`, since any static prefix repeated across epochs fingerprints training rows) + `load_best_model_at_end=True`.
- **Next:** all three **Gemma LoRA (`k=0, 1, 3`)** checkpoints have healthy loss curves, **but** launching Gemma LoRA `k=0` GRPO/DAPO on Colab L4 hit `clipped_ratio=1.0`, `loss=0.0`, `grad_norm=0.0` at step 4 (stopped immediately at `0.00/hr`, `91.15 CU` remaining).
- **Root cause (`src/sft/train.py:112-115`):** Gemma-3's chat template lacked Jinja `{% generation %}` markers, so `src/sft/train.py` silently overwrote it with `SMOLLM_TRAINING_CHAT_TEMPLATE` (`<|im_start|>` / `<|im_end|>`). Both Gemma Full-FT and LoRA were trained to emit `<|im_end|>` (not in Gemma's vocab) instead of `<end_of_turn>` (`106`), causing **100% infinite looping past `</answer>`** (`exact_pct = 0.00%` on all 6 Gemma SFT/LoRA models vs `96.82–100.00%` on SmolLM2).
- **Metric fix:** removed `proper_pct` from `src/eval/gsm8k_inspect.py` and `WORKLOG.md`; **`exact_pct`** (full-output anchored regex `^<reasoning>...</reasoning><answer>...</answer>$`) is now the primary tag-compliance metric.
