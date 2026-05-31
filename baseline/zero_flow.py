from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/synthetic_flow")
    parser.add_argument("--output-dir", default="outputs/zero_flow")
    args = parser.parse_args()
    flow = np.load(Path(args.data_dir) / "val.npz")["flow"].astype(np.float32)
    pred = np.zeros_like(flow)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "predictions.npz", flow=pred)
    (output_dir / "metadata.json").write_text(json.dumps({"method": "zero_flow"}, indent=2) + "\n")


if __name__ == "__main__":
    main()
