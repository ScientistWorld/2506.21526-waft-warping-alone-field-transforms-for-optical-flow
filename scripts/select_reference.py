#!/usr/bin/env python3
"""Install the reference: of the reference seeds in MODELS_DIR (ref_seed0..2),
the one with the median public-validation EPE (mean of both passes) becomes
outputs/waft_mini.

Taking the median (not the best) seed keeps the stored reference neither lucky
nor unlucky. Only the public validation labels are used for the choice."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
SEEDS = ("ref_seed0", "ref_seed1", "ref_seed2")


def val_epe(model_dir: Path, flow: np.ndarray) -> float:
    with np.load(model_dir / "val_predictions.npz", allow_pickle=False) as data:
        return float(np.mean([np.linalg.norm(data[p].astype(np.float64) - flow, axis=1).mean() for p in ("clean", "final")]))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=str(WS / "tmp" / "models"))
    parser.add_argument("--out", default=str(WS / "outputs" / "waft_mini"))
    parser.add_argument("--record", default=None, help="optional JSON file for the selection record")
    args = parser.parse_args()
    models, out = Path(args.models), Path(args.out)

    with np.load(WS / "data" / "flow_val.npz", allow_pickle=False) as data:
        flow = data["flow"].astype(np.float64)
    scores = {tag: val_epe(models / tag, flow) for tag in SEEDS if (models / tag / "metadata.json").is_file()}
    if not scores:
        print("no reference seeds available")
        return 1
    ranked = sorted(scores, key=scores.get)
    chosen = ranked[len(ranked) // 2]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    src = models / chosen
    for name in ("model.pt", "val_predictions.npz", "test_predictions.npz"):
        shutil.copy2(src / name, out / name)
    meta = json.loads((src / "metadata.json").read_text())
    meta["method"] = "waft_mini"
    meta["selected_from"] = chosen
    meta["selection"] = {"val_epe_mean_of_passes": scores, "rule": "median of the reference seeds"}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    record = {"val_epe_mean_of_passes": scores, "chosen_median": chosen}
    if args.record:
        Path(args.record).parent.mkdir(parents=True, exist_ok=True)
        Path(args.record).write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
