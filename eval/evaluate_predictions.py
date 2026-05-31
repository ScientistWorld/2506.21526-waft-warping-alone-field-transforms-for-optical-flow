from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def compute_metrics(prediction_path: Path, target_flow: np.ndarray) -> dict[str, float]:
    pred = np.load(prediction_path)["flow"].astype(np.float32)
    if pred.shape != target_flow.shape:
        raise ValueError(f"Prediction shape {pred.shape} does not match target {target_flow.shape}")
    epe_map = np.linalg.norm(pred - target_flow, axis=1)
    mag = np.maximum(np.linalg.norm(target_flow, axis=1), 1e-6)
    fl = np.logical_and(epe_map > 3.0, (epe_map / mag) > 0.05)
    return {
        "epe": float(epe_map.mean()),
        "px1_accuracy": float((epe_map < 1.0).mean()),
        "fl_all": float(100.0 * fl.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/synthetic_flow")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--scores", default="scoring/scores.json")
    args = parser.parse_args()

    target_flow = np.load(Path(args.data_dir) / "val.npz")["flow"].astype(np.float32)
    outputs_dir = Path(args.outputs_dir)
    results: dict[str, dict[str, dict[str, float]]] = {
        "synthetic_zero_shot": {"results": {}},
        "warping_ablation": {"results": {}},
    }

    method_paths = {
        "waft_mini": outputs_dir / "waft" / "predictions.npz",
        "no_warp_ablation": outputs_dir / "no_warp" / "predictions.npz",
        "zero_flow": outputs_dir / "zero_flow" / "predictions.npz",
    }
    for name, path in method_paths.items():
        if path.exists():
            metrics = compute_metrics(path, target_flow)
            if name in {"waft_mini", "zero_flow"}:
                results["synthetic_zero_shot"]["results"][name] = metrics
            if name in {"waft_mini", "no_warp_ablation"}:
                results["warping_ablation"]["results"][name] = metrics

    Path(args.scores).parent.mkdir(parents=True, exist_ok=True)
    Path(args.scores).write_text(json.dumps({"experiments": results}, indent=2) + "\n")
    print(json.dumps({"experiments": results}, indent=2))


if __name__ == "__main__":
    main()
