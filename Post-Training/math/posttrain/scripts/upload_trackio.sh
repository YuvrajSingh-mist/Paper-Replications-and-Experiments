#!/usr/bin/env bash
# Export local Trackio SQLite projects (metrics + PNG charts) → Mathy/trackio/ on Hub.
#
#   ./scripts/upload_trackio.sh
#   PROJECTS='mathy-sft mathy-sft-lora-optuna' ./scripts/upload_trackio.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export HUB_DATA="${HUB_DATA:-YuvrajSingh9886/Mathy}"
export TRACKIO_CACHE="${TRACKIO_CACHE:-${HOME}/.cache/huggingface/trackio}"
export OUT_ROOT="${OUT_ROOT:-outputs/trackio-export}"
export PROJECTS="${PROJECTS:-mathy-sft mathy-sft-lora-optuna}"

mkdir -p "$OUT_ROOT"

uv run python - <<'PY'
from __future__ import annotations

import json
import os
import shutil
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from huggingface_hub import HfApi, create_repo
from trackio.sqlite_storage import SQLiteStorage

CACHE = Path(os.environ["TRACKIO_CACHE"])
OUT_ROOT = Path(os.environ["OUT_ROOT"])
HUB = os.environ["HUB_DATA"]
PROJECTS = [p for p in os.environ["PROJECTS"].split() if p]

CHART_KEYS = [
    "train/loss",
    "eval/loss",
    "train/learning_rate",
    "train/grad_norm",
    "train/entropy",
    "eval/entropy",
    "train/train_tokens_per_second",
    "train/elapsed_sec",
]


def _loads(raw) -> dict:
    if raw is None:
        return {}
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode()
    if isinstance(raw, str):
        return json.loads(raw)
    if isinstance(raw, dict):
        return raw
    return {}


def load_series(db_path: Path) -> dict[str, list[dict]]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    by_run: dict[str, list[dict]] = {}
    for row in con.execute(
        "SELECT run_name, step, metrics, timestamp FROM metrics ORDER BY run_name, step, id"
    ):
        by_run.setdefault(row["run_name"], []).append(
            {
                "step": int(row["step"]) if row["step"] is not None else None,
                "timestamp": row["timestamp"],
                "metrics": _loads(row["metrics"]),
            }
        )
    con.close()
    return by_run


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def plot_metric(ax, series_by_run: dict[str, list[dict]], key: str, *, max_legend: int = 12) -> bool:
    any_pts = False
    for run, rows in sorted(series_by_run.items()):
        xs, ys = [], []
        for r in rows:
            m = r["metrics"]
            if key in m and r["step"] is not None and m[key] is not None:
                try:
                    xs.append(float(r["step"]))
                    ys.append(float(m[key]))
                except (TypeError, ValueError):
                    continue
        if not xs:
            continue
        any_pts = True
        label = run if len(series_by_run) <= max_legend else (run[:40] + "…" if len(run) > 40 else run)
        ax.plot(xs, ys, label=label, linewidth=1.4 if len(series_by_run) < 4 else 1.0)
    if not any_pts:
        return False
    ax.set_xlabel("step")
    ax.set_ylabel(key)
    ax.set_title(key)
    ax.grid(True, alpha=0.25)
    if len(series_by_run) > 1:
        ax.legend(fontsize=7, loc="best")
    return True


def export_project(project: str) -> Path:
    db = CACHE / f"{project}.db"
    if not db.is_file():
        raise FileNotFoundError(f"missing Trackio DB: {db}")
    dest = OUT_ROOT / project
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    shutil.copy2(db, dest / f"{project}.db")
    try:
        SQLiteStorage.export_for_static_space(project, dest / "static", db_path_override=db)
    except Exception as e:
        # Some Trackio configs contain empty Arrow structs that Parquet rejects.
        print(f"  warn: static export failed ({type(e).__name__}: {e}); writing metrics JSON fallback")
        static = dest / "static"
        static.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(db)
        con.row_factory = sqlite3.Row
        metrics_rows = [
            {
                "run_name": r["run_name"],
                "step": r["step"],
                "timestamp": r["timestamp"],
                "metrics": _loads(r["metrics"]),
            }
            for r in con.execute("SELECT run_name, step, timestamp, metrics FROM metrics ORDER BY id")
        ]
        configs_rows = [
            {
                "run_name": r["run_name"],
                "created_at": r["created_at"],
                "config": _loads(r["config"]),
            }
            for r in con.execute("SELECT run_name, created_at, config FROM configs ORDER BY id")
        ]
        con.close()
        (static / "metrics.json").write_text(json.dumps(metrics_rows, default=str))
        (static / "configs.json").write_text(json.dumps(configs_rows, default=str))
        runs_meta = []
        for name, rows in load_series(db).items():
            runs_meta.append(
                {
                    "id": name,
                    "name": name,
                    "last_step": rows[-1]["step"] if rows else None,
                    "log_count": len(rows),
                }
            )
        (static / "runs.json").write_text(json.dumps(runs_meta, indent=2))
        (static / "EXPORT_NOTE.txt").write_text(
            f"Trackio export_for_static_space failed:\n{type(e).__name__}: {e}\n"
            "Fell back to metrics.json + configs.json.\n"
        )

    series = load_series(db)
    for run, rows in series.items():
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in run)[:120]
        write_jsonl(
            dest / "runs" / f"{safe}.jsonl",
            [{"step": r["step"], "timestamp": r["timestamp"], **r["metrics"]} for r in rows],
        )

    manifest = {"project": project, "db": f"{project}.db", "runs": []}
    charts_dir = dest / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    all_keys: set[str] = set()
    for run, rows in series.items():
        keys: set[str] = set()
        for r in rows:
            keys |= set(r["metrics"])
        all_keys |= keys
        manifest["runs"].append(
            {
                "name": run,
                "n_points": len(rows),
                "last_step": rows[-1]["step"] if rows else None,
                "metric_keys": sorted(keys),
            }
        )

    for key in CHART_KEYS:
        if key not in all_keys:
            continue
        fig, ax = plt.subplots(figsize=(10, 4.5), dpi=140)
        if plot_metric(ax, series, key):
            fig.tight_layout()
            out = charts_dir / f"{key.replace('/', '__')}.png"
            fig.savefig(out)
            print(f"  chart → {out.relative_to(OUT_ROOT)}")
        plt.close(fig)

    for run, rows in series.items():
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in run)[:80]
        run_keys = [k for k in CHART_KEYS if any(k in r["metrics"] for r in rows)]
        if not run_keys:
            continue
        n = len(run_keys)
        fig, axes = plt.subplots(n, 1, figsize=(10, 3.2 * n), dpi=130, sharex=True)
        if n == 1:
            axes = [axes]
        for ax, key in zip(axes, run_keys):
            plot_metric(ax, {run: rows}, key)
        fig.suptitle(run, fontsize=10)
        fig.tight_layout()
        out = charts_dir / "by_run" / f"{safe}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)
        plt.close(fig)

    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (dest / "README.md").write_text(
        f"""# Trackio export — `{project}`

Local Trackio SQLite dump + PNG charts for Mathy post-training.

| Path | Contents |
| --- | --- |
| `{project}.db` | Raw Trackio DB (`trackio show --project {project}`) |
| `static/` | Parquet + `runs.json` (Trackio static-space export) |
| `charts/` | Overlay PNGs (`train__loss.png`, `eval__loss.png`, …) |
| `charts/by_run/` | Per-run multi-panel PNGs |
| `runs/*.jsonl` | Flattened step metrics |
| `manifest.json` | Run list + metric keys |

Source cache: `~/.cache/huggingface/trackio/{project}.db`
"""
    )
    print(f"exported {project} → {dest} ({len(series)} runs)")
    return dest


OUT_ROOT.mkdir(parents=True, exist_ok=True)
exported = [export_project(p) for p in PROJECTS]
(OUT_ROOT / "README.md").write_text(
    """# Mathy Trackio exports

PNG charts + SQLite/parquet dumps from local Trackio projects.

- `mathy-sft/` — full-parameter GSM8K SFT
- `mathy-sft-lora-optuna/` — LoRA Optuna Round-1 (lr, r, alpha)

Re-open a DB locally:

```bash
cp trackio/mathy-sft/mathy-sft.db ~/.cache/huggingface/trackio/
uv run trackio show --project mathy-sft
```
"""
)

api = HfApi()
create_repo(HUB, repo_type="dataset", exist_ok=True, private=False)
readme = OUT_ROOT / "README.md"
if readme.is_file():
    api.upload_file(
        path_or_fileobj=str(readme),
        path_in_repo="trackio/README.md",
        repo_id=HUB,
        repo_type="dataset",
        commit_message="trackio/README.md",
    )
for p in exported:
    api.upload_folder(
        folder_path=str(p),
        path_in_repo=f"trackio/{p.name}",
        repo_id=HUB,
        repo_type="dataset",
        commit_message=f"trackio/{p.name}: DB + PNG charts",
    )
    print(f"https://huggingface.co/datasets/{HUB}/tree/main/trackio/{p.name}")
PY
