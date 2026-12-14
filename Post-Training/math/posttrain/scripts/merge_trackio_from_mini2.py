#!/usr/bin/env python3
"""Merge Trackio SQLite projects from mini2 into this machine's local cache.

Only copies real rows. Never invents metrics. Safe alongside a live local trainer:
existing local run_names are left alone unless --replace-runs is passed for a
named run (default: only insert runs missing locally).
"""
from __future__ import annotations

import argparse
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path

PROJECTS = (
    "mathy-sft",
    "mathy-sft-optuna",
    "mathy-sft-lora",
    "mathy-sft-lora-optuna",
)
TABLES = (
    "metrics",
    "configs",
    "system_metrics",
    "traces",
    "alerts",
)


def _pull(remote: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    # Copy whole dir; ignore locks.
    subprocess.check_call(
        [
            "rsync",
            "-az",
            "--exclude",
            "*.lock",
            f"{remote}:~/.cache/huggingface/trackio/",
            str(dest) + "/",
        ]
    )


def _run_names(conn: sqlite3.Connection) -> set[str]:
    try:
        return {r[0] for r in conn.execute("SELECT DISTINCT run_name FROM metrics")}
    except sqlite3.Error:
        return set()


def _table_cols(conn: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]


def _max_step(conn: sqlite3.Connection, run: str) -> int:
    try:
        row = conn.execute(
            "SELECT COALESCE(MAX(step), -1) FROM metrics WHERE run_name=?", (run,)
        ).fetchone()
        return int(row[0]) if row else -1
    except sqlite3.Error:
        return -1


def merge_db(src_path: Path, dst_path: Path, replace_runs: set[str]) -> dict[str, int]:
    if not src_path.is_file():
        return {}
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if not dst_path.is_file():
        shutil.copy2(src_path, dst_path)
        return {"copied_new_db": 1}

    src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
    dst = sqlite3.connect(dst_path)
    dst.execute("PRAGMA busy_timeout=5000")
    # Never re-import wiped / non-canonical full-FT leftovers.
    skip_sub = ("max2048", "max1472")
    local_runs = _run_names(dst)
    remote_runs = {r for r in _run_names(src) if not any(s in r for s in skip_sub)}
    to_add = sorted(remote_runs - local_runs)
    # Refresh runs that are newer on mini2 (live Optuna) or explicitly requested.
    to_replace: list[str] = []
    for run in sorted(remote_runs & local_runs):
        if run in replace_runs or _max_step(src, run) > _max_step(dst, run):
            to_replace.append(run)
    stats: dict[str, int] = {"added_runs": 0, "replaced_runs": 0, "rows": 0}

    for run in to_replace:
        for table in TABLES:
            try:
                dst.execute(f"DELETE FROM {table} WHERE run_name=?", (run,))
            except sqlite3.Error:
                pass
        stats["replaced_runs"] += 1

    targets = set(to_add) | set(to_replace)
    if not targets:
        src.close()
        dst.close()
        return stats

    for table in TABLES:
        try:
            src_cols = _table_cols(src, table)
            dst_cols = _table_cols(dst, table)
        except sqlite3.Error:
            continue
        if not src_cols or "run_name" not in src_cols:
            continue
        # Insert intersection of columns, skip auto id if present so SQLite assigns.
        cols = [c for c in src_cols if c in dst_cols and c != "id"]
        if not cols:
            continue
        placeholders = ",".join("?" for _ in cols)
        col_list = ",".join(cols)
        q = f"SELECT {col_list} FROM {table} WHERE run_name=?"
        ins = f"INSERT INTO {table} ({col_list}) VALUES ({placeholders})"
        for run in targets:
            rows = src.execute(q, (run,)).fetchall()
            if not rows:
                continue
            dst.executemany(ins, rows)
            stats["rows"] += len(rows)
    stats["added_runs"] = len(to_add)
    dst.commit()
    src.close()
    dst.close()
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--remote", default="mini2")
    ap.add_argument(
        "--trackio-dir",
        type=Path,
        default=Path.home() / ".cache/huggingface/trackio",
    )
    ap.add_argument(
        "--replace-runs",
        default="",
        help="Comma-separated run_names to refresh from mini2 even if present locally",
    )
    args = ap.parse_args()
    replace = {x.strip() for x in args.replace_runs.split(",") if x.strip()}

    with tempfile.TemporaryDirectory(prefix="trackio-mini2-") as tmp:
        pull_dir = Path(tmp) / "remote"
        print(f"pulling Trackio DBs from {args.remote} …")
        _pull(args.remote, pull_dir)
        for name in PROJECTS:
            src = pull_dir / f"{name}.db"
            dst = args.trackio_dir / f"{name}.db"
            if not src.is_file():
                print(f"  skip missing {name}.db on remote")
                continue
            stats = merge_db(src, dst, replace)
            print(f"  {name}: {stats}")
    print("done")


if __name__ == "__main__":
    main()
