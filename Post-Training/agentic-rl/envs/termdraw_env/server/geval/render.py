# SPDX-License-Identifier: BSD-3-Clause
"""Playwright ASCII→PNG render (same as TermDraw-Bench ``render_ascii.mjs``)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

_GEVAL_DIR = Path(__file__).resolve().parent
_RENDER_JS = _GEVAL_DIR / "render_ascii.mjs"


def render_ascii_to_png(ascii_path: str | Path, out_path: str | Path) -> Path:
    ascii_file = Path(ascii_path).resolve()
    output_file = Path(out_path).resolve()
    if not ascii_file.exists():
        raise FileNotFoundError(f"ASCII input not found: {ascii_file}")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Prefer env-local node_modules; fall back to TERMDRAW_BENCH_ROOT if set.
    env = os.environ.copy()
    node_path = _GEVAL_DIR / "node_modules"
    if node_path.is_dir():
        env["NODE_PATH"] = str(node_path) + os.pathsep + env.get("NODE_PATH", "")

    try:
        subprocess.run(
            ["node", str(_RENDER_JS), str(ascii_file), str(output_file)],
            cwd=str(_GEVAL_DIR),
            check=True,
            env=env,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Node.js required for PNG rendering. Install Node, then "
            f"`cd {_GEVAL_DIR} && npm install && npx playwright install chromium`."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Playwright PNG render failed. Run "
            f"`cd {_GEVAL_DIR} && npm install && npx playwright install chromium`.\n"
            f"stderr: {exc.stderr}"
        ) from exc
    return output_file
