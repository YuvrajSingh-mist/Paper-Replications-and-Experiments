# TermDraw single-turn RL (`single-turn-agentic-rl`)

Turn [TermDraw-Bench](https://yuvrajsingh-mist.github.io/ASCIITermDraw-Benchmark/) into a **single-turn** train loop:

| Piece | What we use |
| --- | --- |
| Data | [`YuvrajSingh9886/asciitermdraw-bench-public`](https://huggingface.co/datasets/YuvrajSingh9886/asciitermdraw-bench-public) (12 public tasks) |
| Env | Local OpenEnv-shaped `TermDrawEnv` (`reset` → prompt, `step(ascii)` → reward) |
| Reward | Fast **assertion** scorer (labels / edges) — no API judge required for training |
| Trainer | **TRL** `SFTTrainer` + `GRPOTrainer` |
| Rollouts | `termdraw-rollouts` — generate + score JSONL |

Official leaderboard scoring still uses the DeepEval / LLM judge in the benchmark repo. Training uses the cheap structural reward so you can iterate on Mac (MPS) or a small GPU.

This branch is **separate** from the Wordle multi-turn OpenEnv work that landed on `master`.

## Layout

```
configs/sft.yaml | grpo.yaml
src/termdraw_rl/
  data/prepare.py      # HF task download → datasets
  rewards/assertions.py
  envs/termdraw.py     # single-turn env
  rollouts/fetch.py    # rollout fetcher
  train_sft.py | train_grpo.py
scripts/setup.sh | train_*.sh | fetch_rollouts.sh | run_full.sh
```

## Quick start

```bash
cd Post-Training/agentic-rl
./scripts/setup.sh
./scripts/fetch_rollouts.sh --limit 2
./scripts/train_sft.sh --max-steps 5
./scripts/train_grpo.sh --model outputs/sft-termdraw-smollm2-360m/final --max-steps 5
./scripts/run_full.sh
```

## Verifiers note

Prime **Verifiers** is great for env packaging, but its trainer (`prime-rl`) wants NVIDIA. Here the **env contract** is OpenEnv-shaped + the same assertion reward a Verifiers taskset could wrap later; **training stays TRL** so Mac / small CUDA smokes stay possible.

## Task format (site / HF)

Each public task: `prompt.txt`, `reference.ascii`, `assertions.json` (+ `source.*` for editing). Categories: box-layout, network topology, diagram editing, software architecture.
