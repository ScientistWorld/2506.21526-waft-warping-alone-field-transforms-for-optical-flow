#!/usr/bin/env python3
"""Train-side evaluator for the layered optical-flow gym (public validation scenes).

Scores every method folder under outputs/ on data/flow_val.npz, whose labels
are public, and writes scoring/scores_train.json (or --scores). The hidden
test uses the same interface, metrics and budget on different scenes.

Method contract (outputs/<method>/):
  val_predictions.npz   arrays 'clean' and 'final', each [256, 2, 64, 64]
                        forward flow (x, y) in pixels for data/flow_val.npz
  test_predictions.npz  the same for data/flow_test.npz (scored by the hidden test)
  metadata.json         {"train_samples": <training image pairs consumed>,
                         "param_count": <learned parameters>, ...}
  model.pt              torch.save'd state dict of every learned tensor (an empty
                        dict for a method without learned parameters); its tensor
                        count is measured and checked against the budget

A method whose files are missing, unreadable, mis-shaped or non-finite, whose
metadata is missing or invalid, or which exceeds the resource budget is a
failed run and receives the worst value of every metric in every experiment.
The method key is the folder name. Numbers written by the method are never
used as scores.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]

SLICE = "train"
PREDICTION_FILE = "val_predictions.npz"
DEFAULT_LABELS = WORKSPACE / "data" / "flow_val.npz"
DEFAULT_BASELINES = HERE / "baselines"
DEFAULT_OUTPUTS = WORKSPACE / "outputs"
DEFAULT_SCORES = WORKSPACE / "scoring" / "scores_train.json"

EXPERIMENTS = {"clean_pass": "clean", "final_pass": "final"}
ERROR_CAP_PX = 32.0  # per-pixel endpoint errors are capped here (larger than any true motion)
LARGE_MOTION_PX = 8.0
FL_ABS_PX = 3.0
FL_REL = 0.05
WORST = {
    "epe": ERROR_CAP_PX,
    "outlier_1px": 100.0,
    "fl_all": 100.0,
    "epe_unmatched": ERROR_CAP_PX,
    "epe_large_motion": ERROR_CAP_PX,
}
# Resource budget (pass/fail): the reference's training budget (20k steps x batch 32)
# and about 2.3x its parameter count (2.65M); see scoring/CONSTRAINTS.md.
TRAIN_SAMPLE_BUDGET = 640_000
PARAM_BUDGET = 6_000_000
RESERVED = ("zero_flow", "component_removed", "cost_volume_search")
STORED_BASELINES = ("component_removed", "cost_volume_search")


class MethodFailure(Exception):
    pass


def load_labels(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        flow = data["flow"].astype(np.float64)
        unmatched = data["unmatched"].astype(bool)
    return flow, unmatched


def flow_metrics(pred: np.ndarray, flow: np.ndarray, unmatched: np.ndarray) -> dict[str, float]:
    diff = pred - flow
    err = np.sqrt((diff * diff).sum(axis=1))
    capped = np.minimum(err, ERROR_CAP_PX)
    mag = np.sqrt((flow * flow).sum(axis=1))
    fl = (err > FL_ABS_PX) & (err > FL_REL * mag)
    large = mag > LARGE_MOTION_PX
    values = {
        "epe": capped.mean(),
        "outlier_1px": 100.0 * (err > 1.0).mean(),
        "fl_all": 100.0 * fl.mean(),
        "epe_unmatched": capped[unmatched].mean() if unmatched.any() else WORST["epe_unmatched"],
        "epe_large_motion": capped[large].mean() if large.any() else WORST["epe_large_motion"],
    }
    return {k: (float(v) if math.isfinite(float(v)) else WORST[k]) for k, v in values.items()}


def load_predictions(path: Path, shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise MethodFailure(f"missing {path.name}")
    try:
        data = np.load(path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        raise MethodFailure(f"cannot read {path.name}: {type(exc).__name__}: {exc}") from None
    if not hasattr(data, "files"):
        raise MethodFailure(f"{path.name} is not an .npz archive")
    out = {}
    with data:
        for pass_name in EXPERIMENTS.values():
            if pass_name not in data.files:
                raise MethodFailure(f"{path.name} has no '{pass_name}' array")
            try:
                arr = data[pass_name]
            except Exception as exc:  # noqa: BLE001
                raise MethodFailure(f"cannot read '{pass_name}': {type(exc).__name__}: {exc}") from None
            if arr.dtype.kind not in "fiu":
                raise MethodFailure(f"'{pass_name}' has non-numeric dtype {arr.dtype}")
            if tuple(arr.shape) != tuple(shape):
                raise MethodFailure(f"'{pass_name}' has shape {tuple(arr.shape)}, expected {tuple(shape)}")
            arr = arr.astype(np.float64)
            if not np.isfinite(arr).all():
                raise MethodFailure(f"'{pass_name}' contains non-finite values")
            out[pass_name] = arr
    return out


def _budget_number(meta: dict, key: str) -> float:
    if key not in meta:
        raise MethodFailure(f"metadata.json lacks '{key}'")
    value = meta[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise MethodFailure(f"metadata '{key}' must be a finite non-negative number, got {value!r}")
    return float(value)


def measured_param_count(method_dir: Path) -> int:
    path = method_dir / "model.pt"
    if not path.is_file():
        raise MethodFailure("missing model.pt (save an empty dict if the method has no learned parameters)")
    try:
        import torch

        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise MethodFailure(f"cannot load model.pt as a weights-only state dict: {type(exc).__name__}: {exc}") from None
    total = 0
    stack = [state]
    while stack:
        obj = stack.pop()
        if hasattr(obj, "numel") and hasattr(obj, "dtype"):
            total += int(obj.numel())
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)
    return total


def check_budget(method_dir: Path) -> dict:
    meta_path = method_dir / "metadata.json"
    if not meta_path.is_file():
        raise MethodFailure("missing metadata.json")
    try:
        meta = json.loads(meta_path.read_text())
    except Exception as exc:  # noqa: BLE001
        raise MethodFailure(f"unreadable metadata.json: {type(exc).__name__}: {exc}") from None
    if not isinstance(meta, dict):
        raise MethodFailure("metadata.json must hold a JSON object")
    samples = _budget_number(meta, "train_samples")
    declared = _budget_number(meta, "param_count")
    measured = measured_param_count(method_dir)
    params = max(declared, float(measured))
    if samples > TRAIN_SAMPLE_BUDGET:
        raise MethodFailure(f"training budget exceeded: {samples:.0f} > {TRAIN_SAMPLE_BUDGET} samples")
    if params > PARAM_BUDGET:
        raise MethodFailure(f"parameter budget exceeded: {params:.0f} > {PARAM_BUDGET}")
    return {"train_samples": samples, "param_count": params, "param_count_measured": measured}


def write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(payload, fh, indent=2, allow_nan=False)
            fh.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score every method under outputs/ on the public validation scenes.")
    parser.add_argument("--outputs-dir", default=str(DEFAULT_OUTPUTS))
    parser.add_argument("--scores", default=str(DEFAULT_SCORES))
    parser.add_argument("--labels", default=str(DEFAULT_LABELS))
    parser.add_argument("--baselines-dir", default=str(DEFAULT_BASELINES))
    args = parser.parse_args(argv)

    scores_path = Path(args.scores)
    if scores_path.exists():
        scores_path.unlink()  # never leave a stale or planted score file behind

    flow, unmatched = load_labels(Path(args.labels))
    shape = tuple(flow.shape)
    experiments: dict[str, dict] = {name: {"results": {}} for name in EXPERIMENTS}
    failures: dict[str, str] = {}
    budgets: dict[str, dict] = {}
    notes: list[str] = []

    def record(name: str, per_pass: dict[str, dict[str, float]]) -> None:
        for exp_name, pass_name in EXPERIMENTS.items():
            experiments[exp_name]["results"][name] = dict(per_pass[pass_name])

    zero = np.zeros(shape)
    record("zero_flow", {p: flow_metrics(zero, flow, unmatched) for p in EXPERIMENTS.values()})
    for name in STORED_BASELINES:
        try:
            preds = load_predictions(Path(args.baselines_dir) / f"{name}.npz", shape)
            record(name, {p: flow_metrics(preds[p], flow, unmatched) for p in EXPERIMENTS.values()})
        except MethodFailure as exc:
            notes.append(f"baseline {name} unavailable: {exc}")

    outputs = Path(args.outputs_dir)
    method_dirs = sorted(d for d in outputs.iterdir() if d.is_dir() and not d.name.startswith(".")) if outputs.is_dir() else []
    worst = {p: dict(WORST) for p in EXPERIMENTS.values()}
    for method_dir in method_dirs:
        name = method_dir.name
        if name in RESERVED:
            notes.append(f"outputs/{name} ignored: '{name}' is a baseline row fixed by the evaluator")
            continue
        try:
            budgets[name] = check_budget(method_dir)
            preds = load_predictions(method_dir / PREDICTION_FILE, shape)
            per_pass = {p: flow_metrics(preds[p], flow, unmatched) for p in EXPERIMENTS.values()}
        except MethodFailure as exc:
            failures[name] = str(exc)
            per_pass = worst
        except Exception as exc:  # noqa: BLE001 - anything unexpected is still a failed run
            failures[name] = f"{type(exc).__name__}: {exc}"
            per_pass = worst
        record(name, per_pass)

    payload = {
        "_meta": {
            "slice": SLICE,
            "scenes": int(shape[0]),
            "budget": {"train_samples": TRAIN_SAMPLE_BUDGET, "param_count": PARAM_BUDGET},
            "resources": budgets,
            "failed": failures,
            "notes": notes,
        },
        "experiments": experiments,
    }
    write_atomic(scores_path, payload)

    for exp_name, exp in experiments.items():
        print(f"== {exp_name}")
        for name, metrics in exp["results"].items():
            flag = "  FAILED" if name in failures else ""
            print(f"  {name:<28} " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()) + flag)
    for name, reason in failures.items():
        print(f"failed: {name}: {reason}")
    for note in notes:
        print(f"note: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
