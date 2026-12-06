#!/usr/bin/env python3
"""Freeze the evaluator's fixed baseline rows into eval/ (design-time tool).

  component_removed   <- MODELS_DIR/weaker_no_warp          (same-budget no-warp model)
  cost_volume_search  <- MODELS_DIR/bruteforce_cost_volume  (exhaustive local search)

Validation-split predictions go to eval/train/baselines/, test-split
predictions to eval/test/baselines/, both as float16. The evaluators score
these stored files; nothing a later attempt writes under outputs/ can replace
them."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
SOURCES = {"component_removed": "weaker_no_warp", "cost_volume_search": "bruteforce_cost_volume"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=str(WS / "tmp" / "models"))
    args = parser.parse_args()
    ok = True
    for name, tag in SOURCES.items():
        src = Path(args.models) / tag
        for split, dst_dir in (("val", WS / "eval/train/baselines"), ("test", WS / "eval/test/baselines")):
            path = src / f"{split}_predictions.npz"
            if not path.is_file():
                print(f"missing {path}")
                ok = False
                continue
            with np.load(path, allow_pickle=False) as data:
                arrays = {k: data[k].astype(np.float16) for k in ("clean", "final")}
            dst_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst_dir / f"{name}.npz", **arrays)
            print(f"installed {dst_dir / (name + '.npz')} from {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
