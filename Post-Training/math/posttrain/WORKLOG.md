# Worklog: Math post-training on Mac Minis (GSM8K)

> Living notes for a [style of write-up like Anshuman’s GSM8K worklog](https://heyyanshuman.com/posts/posttraining_gsm8k_worklog/).  
> Keep this file updated as we go; later we can turn sections into tables/figures for a public post.

**Baseline model (current):** `HuggingFaceTB/SmolLM-360M-Instruct` (set in configs / CLI — code is model-agnostic).  
**Task:** GSM8K grade-school math with explicit reasoning tags.  
**Hardware:** Apple Silicon Mac Minis — trainer on MPS (TRL + PEFT); GRPO rollouts on sibling Minis via **vllm-metal** HTTP + LoRA sync.  
**Code root:** `Post-Training/math/posttrain/`

---

## On this page

- [Problem & format](#problem--format)
- [Stack & layout](#stack--layout)
- [Baselines first](#baselines-first)
- [GSM8K data / splits / lengths](#gsm8k-data--splits--lengths)
- [Eval harness choices](#eval-harness-choices)
- [Getting training to run at all](#getting-training-to-run-at-all) *(planned)*
- [SFT warm-up](#sft-warm-up) *(next)*
- [Naive rewards: correctness and format](#naive-rewards-correctness-and-format) *(planned)*
- [Filtering 0/k and k/k groups](#filtering-0k-and-kk-groups) *(planned)*
- [Presampling / pass@k](#presampling--passk) *(planned)*
- [GRPO on Mac Minis](#grpo-on-mac-minis) *(planned)*
- [Where this leaves us](#where-this-leaves-us)
- [Runs referenced](#runs-referenced)

---

## Problem & format

For a GSM8K question we want the model to answer roughly like:

```text
<think>
…step-by-step working…
</think>
<answer>42</answer>
```

System prompt (SFT / GRPO data path — `src/sft/data.py`):

```text
You are an assistant expert at solving math problems.
Think step by step inside <think>...</think>, then put the final numeric
answer inside <answer>...</answer>.
```

Dataset gold still uses `#### <number>`; **eval** rewrites to `<reasoning>…</reasoning>` + `<answer>…</answer>` (`src/eval/tasks/gsm8k.yaml`). SFT data path still mentions `<think>` in places — align train ↔ eval tags before SFT.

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
- This branch baseline = **SmolLM-360M-Instruct** (v1) + GSM8K.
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
| Model | `HuggingFaceTB/SmolLM-360M-Instruct` |
| Prompt | GRPO-style system (mentions few-shot demos) + question; gold uses `<reasoning>`/`<answer>` |
| Shots | k = 1, 2, 3, 4, 5 |
| Few-shot seeds | 7, 42, 1234 (mean±std over seeds) |
| Decode | greedy · batch=32 · max_gen=512 |
| Output | `outputs/lm_eval/SmolLM-360M-Instruct-reasoning-gsm8k-k1-5-3seeds/` |
| Status | Done |

**Scores (n=1319, mean±std over 3 few-shot seeds)**

| k | flex (mean±std) | strict (mean±std) |
| ---: | ---: | ---: |
| 1 | 0.0184±0.0027 | 0.0015±0.0008 |
| 2 | 0.0134±0.0012 | 0.0048±0.0012 |
| 3 | 0.0179±0.0009 | 0.0043±0.0009 |
| 4 | 0.0192±0.0034 | 0.0063±0.0024 |
| 5 | 0.0172±0.0004 | 0.0045±0.0008 |

**Per-seed scores**

| k | flex s=7 | flex s=42 | flex s=1234 | strict s=7 | strict s=42 | strict s=1234 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0182 | 0.0212 | 0.0159 | 0.0023 | 0.0008 | 0.0015 |
| 2 | 0.0144 | 0.0121 | 0.0136 | 0.0045 | 0.0038 | 0.0061 |
| 3 | 0.0174 | 0.0174 | 0.0190 | 0.0038 | 0.0038 | 0.0053 |
| 4 | 0.0190 | 0.0159 | 0.0227 | 0.0053 | 0.0045 | 0.0091 |
| 5 | 0.0174 | 0.0167 | 0.0174 | 0.0045 | 0.0038 | 0.0053 |

**Trace format (mean±std over 3 seeds)** — each cell: matching count; **flex** / **strict** accuracy over full n=1319 (same scale as the score table)

| Pattern | k=1 | k=2 | k=3 | k=4 | k=5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both `<reasoning>`…`</reasoning>` | n=134±5.8 (10.18±0.44%); flex 0.0015±0.0008; strict 0.0015±0.0008 | n=360±13.7 (27.32±1.03%); flex 0.0056±0.0016; strict 0.0048±0.0012 | n=355±7.8 (26.91±0.59%); flex 0.0061±0.0008; strict 0.0043±0.0009 | n=345±5.7 (26.13±0.43%); flex 0.0081±0.0019; strict 0.0063±0.0024 | n=327±15.1 (24.82±1.15%); flex 0.0053±0.0008; strict 0.0040±0.0004 |
| Both `<answer>`…`</answer>` | n=139±9.1 (10.56±0.69%); flex 0.0015±0.0008; strict 0.0015±0.0008 | n=323±5.1 (24.51±0.39%); flex 0.0048±0.0012; strict 0.0048±0.0012 | n=321±5.1 (24.31±0.39%); flex 0.0045±0.0008; strict 0.0043±0.0009 | n=308±5.1 (23.38±0.39%); flex 0.0068±0.0020; strict 0.0063±0.0024 | n=296±10.1 (22.42±0.76%); flex 0.0045±0.0008; strict 0.0045±0.0008 |
| Proper format (reasoning **and** answer tags) | n=119±9.5 (9.00±0.72%); flex 0.0015±0.0008; strict 0.0015±0.0008 | n=319±5.3 (24.18±0.40%); flex 0.0048±0.0012; strict 0.0048±0.0012 | n=318±4.5 (24.08±0.34%); flex 0.0045±0.0008; strict 0.0043±0.0009 | n=307±4.5 (23.30±0.34%); flex 0.0068±0.0020; strict 0.0063±0.0024 | n=294±11.8 (22.29±0.89%); flex 0.0040±0.0004; strict 0.0040±0.0004 |
| No tags, step-by-step prose | n=670±13.2 (50.80±1.00%); flex 0.0104±0.0022; strict 0.0000 | n=76±8.4 (5.79±0.64%); flex 0.0005±0.0004; strict 0.0000 | n=45±3.2 (3.39±0.24%); flex 0.0003±0.0004; strict 0.0000 | n=42±3.6 (3.18±0.27%); flex 0.0003±0.0004; strict 0.0000 | n=38±3.6 (2.88±0.27%); flex 0.0008±0.0008; strict 0.0000 |
| **Overall (all 1319)** | flex 0.0184±0.0027; strict 0.0015±0.0008 | flex 0.0134±0.0012; strict 0.0048±0.0012 | flex 0.0179±0.0009; strict 0.0043±0.0009 | flex 0.0192±0.0034; strict 0.0063±0.0024 | flex 0.0172±0.0004; strict 0.0045±0.0008 |

**How to read a cell:** `n=360±14 (27.3±1.0%)` = how many gens matched the pattern. `flex 0.0055±0.0016; strict 0.0048±0.0012` = fraction of the **full** test set that both matched the pattern **and** were correct (mean±std across seeds).

**Read:** Best mean strict ≈ **k=4** (0.0063±0.0024).


### Reward-format checks (post SFT/GRPO)

Same checks as the reward parser (`src/grpo/utils/rewards.py`):

| Checks | Score | Run / notes |
| --- | --- | --- |
| right number anywhere | TBD | |
| right number in `<answer>` | TBD | |
| exact tag format | TBD | |
| answer **and** format | TBD | |

Also worth a **lenient** vs **strict** column like the reference worklog (format bugs hide real math).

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

**Token lengths** (Qwen2.5 tokenizer, train set) for `<think>…</think><answer>…</answer>` assistants:

| | mean | median | p95 | max |
| --- | --- | --- | --- | --- |
| reasoning only | ~117 | ~106 | ~223 | ~445 |
| full assistant | ~132 | ~121 | ~238 | ~463 |
| full chat seq | ~240 | ~227 | ~371 | ~595 |

**Config choice:** `max_new_tokens` / `max_completion_length` = **512** (covers assistant max ~463). SFT `max_length` = **512** for packed chat seq (truncates a few full-seq outliers near ~595).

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

*(Fill like the reference worklog: first OOM / MPS quirks, batch size, LoRA targets, LR.)*

- [ ] Smoke SFT: `bash scripts/train_sft.sh --max-steps 2`
- [ ] Full SFT on GSM8K train
- [ ] Smoke GRPO with workers up: `bash scripts/train_grpo.sh --max-steps 1 --skip-initial-sync`
- [ ] Note any MPS / vllm-metal / LoRA reload failures here

---

## SFT warm-up

*(Next major step.)*

| Field | Value |
| --- | --- |
| Config | `configs/sft.yaml` |
| Base | `Qwen/Qwen2.5-0.5B-Instruct` |
| Data | GSM8K train → chat messages w/ `<think>` / `<answer>` |
| LoRA | r=16, α=32, all major linear modules |
| LR / epochs | 2e-4 / 1 |
| `max_length` | 512 |
| Output | `outputs/sft-qwen25-05b-gsm8k/final` |
| Post-SFT GSM8K | TBD (strict / lenient table) |

---

## Naive rewards: correctness and format

Current reward (`gsm8k_reward` in `src/grpo/utils/rewards.py`): correctness from `<answer>` (else last number) + light format shaping for tags.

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

- [x] Repo layout: SFT + GRPO + lm-eval on Mac Minis
- [x] GSM8K conversational SFT data + reward helpers
- [x] lm-eval entrypoint; per-task instruct suite on MPS
- [x] Token-length study → generation cap **512**
- [x] Worklog started (this file)
- [x] Baseline `…-gold/` full suite (GSM8K shard refreshed for GRPO-style prompt)

**Next**

- [ ] SFT warm-up on GSM8K (SmolLM-360M-Instruct) toward `<reasoning>`/`<answer>` (align train tags with eval)
- [ ] First GRPO run + rollout autopsy (format vs math)
- [ ] Presample / filter empty-advantage groups
- [ ] Iterate rewards; compare to reference worklog lessons

---

## Runs referenced

| ID / folder | Stage | Model | What | Outcome |
| --- | --- | --- | --- | --- |
| `outputs/lm_eval/SmolLM-360M-Instruct-gold/` | eval | SmolLM-360M-Instruct | full suite MC/ifeval | done (GSM8K moved out) |
| `outputs/lm_eval/SmolLM-360M-Instruct-reasoning-gsm8k-k1-5/` | eval | SmolLM-360M-Instruct | GRPO-prompt GSM8K k=1…5 | done — scores + per-k tag tables in Baselines |
| — | SFT | SmolLM-360M-Instruct | GSM8K LoRA | not started |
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
