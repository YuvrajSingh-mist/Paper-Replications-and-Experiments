#!/usr/bin/env python3
"""Copy Trainer best_model_checkpoint → final/ when load_best was off mid-run.

Usage:
  uv run python scripts/lib/ensure_best_final.py outputs/sft-gsm8k-full-k1
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: ensure_best_final.py <sft_output_dir>", file=sys.stderr)
        return 2
    out = Path(sys.argv[1])
    final = out / "final"
    # Prefer trainer_state from newest checkpoint or final itself.
    states = sorted(out.glob("checkpoint-*/trainer_state.json"), key=lambda p: p.stat().st_mtime)
    if (final / "trainer_state.json").is_file():
        states.append(final / "trainer_state.json")
    if not states:
        print(f"[ensure_best_final] no trainer_state under {out} — skip")
        return 0

    best_ckpt: Path | None = None
    best_metric = None
    for st_path in reversed(states):
        st = json.loads(st_path.read_text())
        raw = st.get("best_model_checkpoint")
        if raw:
            cand = Path(raw)
            if cand.is_dir() and (cand / "config.json").is_file():
                best_ckpt = cand
                best_metric = st.get("best_metric")
                break

    if best_ckpt is None:
        print(f"[ensure_best_final] no best_model_checkpoint on disk — leave {final}")
        return 0

    # Already pointing at best (e.g. load_best_model_at_end worked).
    marker = final / "BEST_FROM_CHECKPOINT"
    if marker.is_file() and marker.read_text().strip() == str(best_ckpt):
        print(f"[ensure_best_final] already restored from {best_ckpt}")
        return 0

    # If final missing, or final is not the best dir contents, restore.
    need = not (final / "config.json").is_file()
    if not need and best_ckpt.resolve() != final.resolve():
        # Compare global_step in trainer_state if present
        fin_st = final / "trainer_state.json"
        if fin_st.is_file():
            fin = json.loads(fin_st.read_text())
            if fin.get("best_model_checkpoint") and Path(fin["best_model_checkpoint"]).resolve() == best_ckpt.resolve():
                # final may still be last weights; check step files via config only — always copy when best differs from last
                last_step = fin.get("global_step")
                best_step = None
                try:
                    best_step = int(best_ckpt.name.split("-")[-1])
                except Exception:
                    pass
                if last_step is not None and best_step is not None and int(last_step) != best_step:
                    need = True
                elif last_step is not None and best_step is not None and int(last_step) == best_step:
                    need = False
                else:
                    need = True
            else:
                need = True
        else:
            need = True

    if not need:
        print(f"[ensure_best_final] final/ already matches best {best_ckpt} (metric={best_metric})")
        marker.write_text(str(best_ckpt) + "\n")
        return 0

    print(f"[ensure_best_final] restoring {best_ckpt} → {final} (best_metric={best_metric})")
    if final.exists():
        bak = out / f"final_last_weights_bak"
        if bak.exists():
            shutil.rmtree(bak)
        final.rename(bak)
        print(f"[ensure_best_final] moved previous final/ → {bak}")
    shutil.copytree(best_ckpt, final)
    marker.write_text(str(best_ckpt) + "\n")
    print(f"[ensure_best_final] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
