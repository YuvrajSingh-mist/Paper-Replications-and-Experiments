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
---

# TermDraw OpenEnv

Single-turn ASCII diagram environment for [TermDraw-Bench](https://yuvrajsingh-mist.github.io/ASCIITermDraw-Benchmark/).

Scaffolded with `openenv init termdraw_env`, then customized:

- `reset(prompt=..., assertions_json=...)` → task observation
- `step(TermdrawAction(ascii_diagram=...))` → structural reward in `[0, 1]`, `done=True`

## Local (no deploy required)

```bash
cd envs/termdraw_env
uv sync
uv run --project . server
```

```python
from termdraw_env import TermdrawAction, TermdrawEnv

with TermdrawEnv(base_url="http://localhost:8000").sync() as client:
    client.reset(prompt="Draw Browser -> CDN", assertions_json='{"required_labels":["Browser","CDN"],"required_edges":[{"from":"Browser","to":"CDN"}]}')
    print(client.step(TermdrawAction(ascii_diagram="[Browser]-->[CDN]")).reward)
```

Optional: `openenv validate --level static --skip-build` then `openenv push` to a Space.
