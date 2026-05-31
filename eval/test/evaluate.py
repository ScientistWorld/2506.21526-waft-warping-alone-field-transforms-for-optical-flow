from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


SLICE = "test"
SPLIT_SEED = 20260531
KNOWN_NAME_ALIASES = {
    "waft": "waft_mini",
    "no_warp": "no_warp_ablation",
}


@dataclass(frozen=True)
class EvalCase:
    data_dir: Path
    outputs_dir: Path
    zero_shot_experiment: str
    ablation_experiment: str


@dataclass(frozen=True)
class MethodOutput:
    name: str
    path: Path
    role: str
    use_warp: bool | None


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def checkpoint_param_count_m(output_dir: Path) -> float | None:
    path = output_dir / "model.pt"
    if not path.exists():
        return None
    try:
        import torch
    except ImportError:
        return None
    state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict):
        return None
    total = 0
    for value in state.values():
        if hasattr(value, "numel"):
            total += int(value.numel())
    return total / 1_000_000.0


def canonical_method_name(prediction_path: Path, metadata: dict) -> str:
    raw_name = metadata.get("method") or prediction_path.parent.name
    raw_name = str(raw_name).strip() or prediction_path.parent.name
    return KNOWN_NAME_ALIASES.get(raw_name, raw_name)


def infer_role(name: str, metadata: dict) -> str:
    if name == "zero_flow":
        return "zero_shot"
    if metadata.get("use_warp") is False or "no_warp" in name:
        return "ablation"
    return "proposed"


def discover_methods(outputs_dir: Path) -> dict[str, MethodOutput]:
    methods: dict[str, MethodOutput] = {}
    for prediction_path in sorted(outputs_dir.glob("*/predictions.npz")):
        metadata = load_json(prediction_path.parent / "metadata.json")
        name = canonical_method_name(prediction_path, metadata)
        methods[name] = MethodOutput(
            name=name,
            path=prediction_path,
            role=infer_role(name, metadata),
            use_warp=metadata.get("use_warp"),
        )
    return methods


def experiment_names_for_method(method: MethodOutput, case: EvalCase) -> list[str]:
    if method.role == "zero_shot":
        return [case.zero_shot_experiment]
    if method.role == "ablation":
        return [case.ablation_experiment]
    return [case.zero_shot_experiment, case.ablation_experiment]


def split_indices(count: int) -> np.ndarray:
    indices = np.random.default_rng(SPLIT_SEED).permutation(count)
    midpoint = count // 2
    return np.sort(indices[midpoint:])


def compute_metrics(prediction_path: Path, target_flow: np.ndarray, indices: np.ndarray) -> dict[str, float]:
    pred = np.load(prediction_path)["flow"].astype(np.float32)
    if pred.shape != target_flow.shape:
        raise ValueError(f"Prediction shape {pred.shape} does not match target {target_flow.shape}")
    pred_slice = pred[indices]
    target_slice = target_flow[indices]
    residual = pred_slice - target_slice
    epe_map = np.linalg.norm(residual, axis=1)
    mag = np.maximum(np.linalg.norm(target_slice, axis=1), 1e-6)
    fl = np.logical_and(epe_map > 3.0, (epe_map / mag) > 0.05)
    motion_threshold = float(np.median(mag))
    small_motion = mag <= motion_threshold
    large_motion = mag > motion_threshold
    signed_bias = np.linalg.norm(residual.mean(axis=(0, 2, 3)))
    return {
        "epe": float(epe_map.mean()),
        "px1_accuracy": float((epe_map < 1.0).mean()),
        "fl_all": float(100.0 * fl.mean()),
        "epe_p90": float(np.quantile(epe_map, 0.90)),
        "small_motion_epe": float(epe_map[small_motion].mean()),
        "large_motion_epe": float(epe_map[large_motion].mean()),
        "endpoint_bias": float(signed_bias),
    }


def add_artifact_constraints(metrics: dict[str, float], method: MethodOutput) -> dict[str, float]:
    metadata = load_json(method.path.parent / "metadata.json")
    param_count_m = metadata.get("param_count_m")
    if param_count_m is None:
        param_count_m = checkpoint_param_count_m(method.path.parent)
    if param_count_m is None:
        param_count_m = 0.0
    metrics["param_count_m"] = float(param_count_m)
    metrics["train_steps_k"] = float(metadata.get("steps", 0)) / 1000.0
    return metrics


def train_roster(train_scores: Path) -> dict[str, set[str]]:
    if not train_scores.exists():
        return {}
    payload = json.loads(train_scores.read_text())
    roster: dict[str, set[str]] = {}
    for experiment_name, experiment in payload.get("experiments", {}).items():
        roster[experiment_name] = set(experiment.get("results", {}).keys())
    return roster


def default_cases(args: argparse.Namespace) -> list[EvalCase]:
    if args.single_case:
        return [
            EvalCase(
                data_dir=Path(args.data_dir),
                outputs_dir=Path(args.outputs_dir),
                zero_shot_experiment=args.zero_shot_experiment,
                ablation_experiment=args.ablation_experiment,
            )
        ]

    cases: list[EvalCase] = []
    standard = [
        ("data/synthetic_flow", "outputs/synthetic_flow", "synthetic_zero_shot", "warping_ablation"),
        (
            "data/synthetic_flow_hard",
            "outputs/synthetic_flow_hard",
            "synthetic_hard_zero_shot",
            "synthetic_hard_warping_ablation",
        ),
    ]
    for data_dir, outputs_dir, zero_exp, ablation_exp in standard:
        if Path(data_dir, "val.npz").exists() and any(Path(outputs_dir).glob("*/predictions.npz")):
            cases.append(EvalCase(Path(data_dir), Path(outputs_dir), zero_exp, ablation_exp))

    if not cases:
        cases.append(
            EvalCase(
                data_dir=Path(args.data_dir),
                outputs_dir=Path(args.outputs_dir),
                zero_shot_experiment=args.zero_shot_experiment,
                ablation_experiment=args.ablation_experiment,
            )
        )
    return cases


def score_cases(
    cases: Iterable[EvalCase],
    roster: dict[str, set[str]],
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    results: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    missing: list[str] = []
    for case in cases:
        target_flow = np.load(case.data_dir / "val.npz")["flow"].astype(np.float32)
        indices = split_indices(target_flow.shape[0])
        methods = discover_methods(case.outputs_dir)
        results.setdefault(case.zero_shot_experiment, {"results": {}})
        results.setdefault(case.ablation_experiment, {"results": {}})

        discovered_by_experiment: dict[str, list[MethodOutput]] = {
            case.zero_shot_experiment: [],
            case.ablation_experiment: [],
        }
        for method in methods.values():
            for experiment_name in experiment_names_for_method(method, case):
                discovered_by_experiment.setdefault(experiment_name, []).append(method)

        for experiment_name, discovered in discovered_by_experiment.items():
            allowed_names = roster.get(experiment_name)
            if allowed_names is None:
                selected = discovered
            else:
                selected = [method for method in discovered if method.name in allowed_names]
                present = {method.name for method in selected}
                missing.extend(f"{experiment_name}:{name}" for name in sorted(allowed_names - present))

            for method in selected:
                metrics = add_artifact_constraints(compute_metrics(method.path, target_flow, indices), method)
                results[experiment_name]["results"][method.name] = metrics

    for experiment_name, expected_names in roster.items():
        scored_names = set(results.get(experiment_name, {}).get("results", {}).keys())
        missing.extend(f"{experiment_name}:{name}" for name in sorted(expected_names - scored_names))

    if missing:
        missing_list = ", ".join(missing)
        raise FileNotFoundError(f"Test slice could not score train methods with missing outputs: {missing_list}")
    return results


def merge_existing(score_path: Path, results: dict) -> dict:
    if not score_path.exists():
        return results
    payload = json.loads(score_path.read_text())
    merged = payload.get("experiments", {})
    merged.update(results)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/synthetic_flow")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--zero-shot-experiment", default="synthetic_zero_shot")
    parser.add_argument("--ablation-experiment", default="warping_ablation")
    parser.add_argument("--single-case", action="store_true")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()

    score_path = Path(args.scores)
    results = score_cases(default_cases(args), train_roster(Path(args.train_scores)))
    if args.merge:
        results = merge_existing(score_path, results)

    payload = {
        "_meta": {
            "slice": SLICE,
            "split_seed": SPLIT_SEED,
            "split": "second deterministic half of a fixed random permutation",
            "train_scores": args.train_scores,
        },
        "experiments": results,
    }
    score_path.parent.mkdir(parents=True, exist_ok=True)
    score_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
