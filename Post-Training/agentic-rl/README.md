# TermDraw OpenEnv + TRL GRPO (`single-turn-agentic-rl`)

[TermDraw-Bench](https://yuvrajsingh-mist.github.io/ASCIITermDraw-Benchmark/) as an OpenEnv env + TRL `GRPOTrainer` (`environment_factory`).

## Scoring (exact bench GEval)

`envs/termdraw_env` rewards match the site:

1. Playwright-render candidate ASCII → PNG  
2. Multimodal judge (OpenAI / Anthropic) → `structural_observations` + `semantics`  
3. Harness **structural** score (all-or-nothing assertion checks)  
4. Judge **semantics_score**  
5. `geval_score = structural + semantics` ∈ `[0, 2]`

Needs `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, plus Node/Playwright in `envs/termdraw_env/server/geval`.

## OpenEnv env

```bash
openenv init termdraw_env   # already scaffolded under envs/termdraw_env
cd envs/termdraw_env/server/geval && npm install && npx playwright install chromium
cd ../.. && uv sync && uv run --project . server
```

Deploy (`openenv push`) is optional.

## Train

```bash
./scripts/setup.sh
export OPENAI_API_KEY=...
./scripts/train_grpo.sh --model HuggingFaceTB/SmolLM2-360M-Instruct
```
