# Logging helpers (math post-training)

Shared across SFT / Optuna / GRPO / eval.

| Piece | Where |
| --- | --- |
| Python (metrics, run logs, Trackio env) | `src/common/logging/` — import `common.logging` |
| Shell (macOS notify, Trackio dashboard) | this folder |

```bash
# notify on job complete
bash scripts/logging/notify.sh 'SFT complete' 'check outputs/…'

# ensure Trackio UI
bash scripts/logging/trackio_dash.sh mathy-sft
# → http://127.0.0.1:7860/?project=mathy-sft

# emit Trackio env from a config (used by train_sft.sh / sweep.sh)
uv run python -m common.logging.tracking configs/sft.yaml --mode sft --check
```
