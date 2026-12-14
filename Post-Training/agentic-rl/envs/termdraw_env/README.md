---
title: TermDraw Env
emoji: 📐
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
tags:
  - openenv
  - termdraw
  - ascii
  - geval
---

# TermDraw OpenEnv

Single-turn ASCII diagram env for [TermDraw-Bench](https://yuvrajsingh-mist.github.io/ASCIITermDraw-Benchmark/).

Scaffolded with `openenv init termdraw_env`. Rewards match the benchmark GEval path:

1. Playwright-render candidate ASCII → PNG  
2. Multimodal judge (OpenAI / Anthropic) returns `structural_observations` + `semantics`  
3. Harness computes **structural** score (all-or-nothing assertion checks)  
4. Uses judge **semantics_score**  
5. `geval_score = structural + semantics` ∈ `[0, 2]` (same as the site)

## Local

```bash
cd envs/termdraw_env
uv sync
cd server/geval && npm install && npx playwright install chromium && cd ../..
export OPENAI_API_KEY=...   # or ANTHROPIC_API_KEY
uv run --project . server
```

Optional: `openenv push` to deploy a Space.
