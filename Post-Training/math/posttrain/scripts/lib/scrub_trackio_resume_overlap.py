#!/usr/bin/env python3
"""Remove dead-end Trackio metrics after a Trainer --resume rewind.

When a run crashes past the last checkpoint and is resumed, Trackio keeps the
orphaned post-checkpoint logs, then appends a second pass from the checkpoint
global_step. Plots of train/global_step then look like a rewind/overlap.

This finds the first large downward jump in train/global_step within a run and
deletes pre-jump rows with global_step > the resume step (default: jump target).

  uv run python scripts/lib/scrub_trackio_resume_overlap.py \\
    --db ~/.cache/huggingface/trackio/mathy-sft.db \\
    --run-name sft-full-gsm8k-k3-seed7-lr2.91e-04

  # dry-run (default):
  ... --dry-run
  # apply:
  ... --apply
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _parse_metrics(raw: Any) -> dict[str, Any]:
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode()
    if isinstance(raw, str):
        return json.loads(raw)
    if isinstance(raw, dict):
        return raw
    raise TypeError(f"unexpected metrics payload type: {type(raw)}")


def _train_global_step(m: dict[str, Any]) -> int | None:
    for k in ("train/global_step", "global_step", "train/train_global_step"):
        if k in m and m[k] is not None:
            return int(m[k])
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--db",
        type=Path,
        default=Path.home() / ".cache/huggingface/trackio/mathy-sft.db",
    )
    p.add_argument("--run-name", required=True)
    p.add_argument(
        "--min-drop",
        type=int,
        default=50,
        help="Treat global_step decrease of this many steps as a resume rewind",
    )
    p.add_argument(
        "--checkpoint-step",
        type=int,
        default=None,
        help="Keep pre-jump rows with global_step <= this (default: resume jump target)",
    )
    p.add_argument("--dry-run", action="store_true", default=True)
    p.add_argument("--apply", action="store_true", help="Actually DELETE rows (implies not dry-run)")
    args = p.parse_args()
    dry = not args.apply

    db = args.db.expanduser().resolve()
    if not db.is_file():
        raise SystemExit(f"missing db: {db}")

    con = sqlite3.connect(str(db))
    rows = con.execute(
        "SELECT id, metrics FROM metrics WHERE run_name=? ORDER BY id",
        (args.run_name,),
    ).fetchall()
    if not rows:
        raise SystemExit(f"no metrics for run_name={args.run_name!r}")

    series: list[tuple[int, int]] = []
    for rid, raw in rows:
        g = _train_global_step(_parse_metrics(raw))
        if g is not None:
            series.append((int(rid), g))

    drop: tuple[tuple[int, int], tuple[int, int]] | None = None
    for a, b in zip(series, series[1:]):
        if b[1] + args.min_drop < a[1]:
            drop = (a, b)
            break
    if drop is None:
        print("no resume rewind detected — nothing to scrub")
        return

    (pre_id, pre_g), (post_id, post_g) = drop
    # Prefer explicit ckpt; else assume resume restarts at/just after last saved step.
    # Using post_g alone would keep a duplicate pre-crash row at the jump target.
    ckpt = args.checkpoint_step if args.checkpoint_step is not None else max(0, post_g - 1)
    print(
        f"rewind detected: id={pre_id} global_step={pre_g} → id={post_id} global_step={post_g}"
    )
    print(f"checkpoint_step keep ≤ {ckpt}; delete orphaned rows with id < {post_id} and global_step > {ckpt}")

    orphan_ids: list[int] = []
    for rid, raw in rows:
        if rid >= post_id:
            continue
        g = _train_global_step(_parse_metrics(raw))
        if g is not None and g > ckpt:
            orphan_ids.append(rid)

    print(f"orphan metric rows: {len(orphan_ids)}")
    if orphan_ids:
        print(f"  id range {orphan_ids[0]}…{orphan_ids[-1]}")

    if dry:
        print("dry-run only — pass --apply to delete (db will be backed up first)")
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = db.with_suffix(db.suffix + f".bak-{stamp}")
    shutil.copy2(db, backup)
    print(f"backup → {backup}")

    con.execute("BEGIN")
    try:
        con.executemany("DELETE FROM metrics WHERE id=?", [(i,) for i in orphan_ids])
        con.commit()
    except Exception:
        con.rollback()
        raise
    left = con.execute(
        "SELECT COUNT(*) FROM metrics WHERE run_name=?", (args.run_name,)
    ).fetchone()[0]
    print(f"deleted {len(orphan_ids)}; remaining metrics rows for run: {left}")
    con.close()


if __name__ == "__main__":
    main()
