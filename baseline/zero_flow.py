#!/usr/bin/env python3
"""Zero-motion predictor, written in the gym's method format (a format example).

The evaluators already report a fixed `zero_flow` row; this script only shows
the files a method must leave in outputs/<method>/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[1]


def zeros_like_split(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        shape = data["image1_clean"].shape
    flow_shape = (shape[0], 2, shape[2], shape[3])
    return {"clean": np.zeros(flow_shape, np.float32), "final": np.zeros(flow_shape, np.float32)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, help="e.g. outputs/my_zero_flow (not a reserved baseline name)")
    parser.add_argument("--val", default=str(WORKSPACE / "data" / "flow_val.npz"))
    parser.add_argument("--test", default=str(WORKSPACE / "data" / "flow_test.npz"))
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "val_predictions.npz", **zeros_like_split(Path(args.val)))
    np.savez_compressed(out / "test_predictions.npz", **zeros_like_split(Path(args.test)))
    torch.save({}, out / "model.pt")  # required file; empty because nothing is learned
    meta = {"method": "zero_flow_example", "train_samples": 0, "param_count": 0}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
