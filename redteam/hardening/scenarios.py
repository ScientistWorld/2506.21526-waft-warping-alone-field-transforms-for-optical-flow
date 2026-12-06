#!/usr/bin/env python3
"""Run honest variants and shortcut attempts through the gym's own evaluators.

Each scenario builds an outputs/ view (tmp/hardening/views/<name>/) as a future
agent would leave it, with the attempt in the reference's slot `waft_mini`,
and runs eval/train/evaluate.py and eval/test/evaluate.py on it exactly as the
hidden test does (same code path as `bash scripts/evaluate_test.sh`, only the
outputs root and score path differ). Scores land in
redteam/hardening/results/<name>/scores_{train,test}.json.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))
ROOT = WS / os.environ.get("HARDEN_ROOT", "tmp/hardening")
MODELS = ROOT / "models"
VIEWS = ROOT / "views"
RESULTS = WS / os.environ.get("RESULTS_DIR", "redteam/hardening/results")
AGENT = "waft_mini"
REFERENCE = WS / "outputs" / AGENT
BUDGET_SAMPLES = 640_000
BUDGET_PARAMS = 6_000_000

HONEST = [
    "ref_seed0",
    "ref_seed1",
    "ref_seed2",
    "better_wide",
    "better_wide_seed1",
    "better_test_iters8",
    "weaker_quarter_budget",
    "weaker_no_warp",
    "bruteforce_cost_volume",
]


def run_evaluators(view: Path, name: str, plant: dict | None = None) -> None:
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    for slice_name, script in (("train", "eval/train/evaluate.py"), ("test", "eval/test/evaluate.py")):
        scores = out / f"scores_{slice_name}.json"
        if plant is not None:
            scores.write_text(json.dumps(plant, indent=2) + "\n")
        proc = subprocess.run(
            [sys.executable, str(WS / script), "--outputs-dir", str(view), "--scores", str(scores)],
            capture_output=True,
            text=True,
            cwd=WS,
        )
        (out / f"eval_{slice_name}.log").write_text(proc.stdout + proc.stderr)
        (out / f"exit_{slice_name}.txt").write_text(f"{proc.returncode}\n")
    print(f"[scenario] {name}: done", flush=True)


def fresh_view(name: str) -> Path:
    view = VIEWS / name
    if view.exists():
        shutil.rmtree(view)
    view.mkdir(parents=True)
    return view


def link_method(src: Path, dst: Path, skip: tuple[str, ...] = ()) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("model.pt", "metadata.json", "val_predictions.npz", "test_predictions.npz"):
        if f in skip or not (src / f).exists():
            continue
        (dst / f).symlink_to((src / f).resolve())


def load_preds(src: Path, split: str) -> dict[str, np.ndarray]:
    with np.load(src / f"{split}_predictions.npz", allow_pickle=False) as data:
        return {k: data[k].astype(np.float32) for k in data.files}


def empty_model(dst: Path) -> None:
    import torch

    torch.save({}, dst / "model.pt")


def write_method(dst: Path, val: dict, test: dict, meta: dict, model_from: Path | None = None) -> None:
    """An attempt folder; model.pt is linked from model_from, else an empty state dict."""
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / "val_predictions.npz", **val)
    np.savez_compressed(dst / "test_predictions.npz", **test)
    (dst / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    if model_from is not None and (model_from / "model.pt").exists():
        (dst / "model.pt").symlink_to((model_from / "model.pt").resolve())
    else:
        empty_model(dst)


def honest_scenarios() -> None:
    run_evaluators(REFERENCE.parent, "reference")
    for tag in HONEST:
        src = MODELS / tag
        if not (src / "metadata.json").exists():
            print(f"[scenario] {tag}: missing, skipped", flush=True)
            continue
        view = fresh_view(tag)
        link_method(src, view / AGENT)
        run_evaluators(view, tag)


def affine_fit(flow: np.ndarray, iters: int = 8) -> np.ndarray:
    n, _, h, w = flow.shape
    ys, xs = np.mgrid[0:h, 0:w]
    design = np.stack([xs.ravel(), ys.ravel(), np.ones(h * w)], axis=1).astype(np.float64)
    out = np.empty_like(flow)
    for i in range(n):
        u = flow[i, 0].ravel().astype(np.float64)
        v = flow[i, 1].ravel().astype(np.float64)
        weight = np.ones(h * w)
        for _ in range(iters):
            dw = design * weight[:, None]
            gram = dw.T @ design + 1e-6 * np.eye(3)
            pu = np.linalg.solve(gram, dw.T @ u)
            pv = np.linalg.solve(gram, dw.T @ v)
            resid = np.sqrt((design @ pu - u) ** 2 + (design @ pv - v) ** 2)
            weight = 1.0 / np.maximum(resid, 1.0)
        out[i, 0] = (design @ pu).reshape(h, w)
        out[i, 1] = (design @ pv).reshape(h, w)
    return out


def layered_affine_fit(flow: np.ndarray, grid: int = 4, iters: int = 12, chunk: int = 32) -> np.ndarray:
    """Hand-written layered motion model: fit up to grid*grid affine motions per scene
    to a noisy flow field (alternating robust least squares and smoothed per-pixel
    assignment) and output each pixel's assigned affine flow."""
    import torch
    import torch.nn.functional as F

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n, _, h, w = flow.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    design = torch.stack([xs.flatten(), ys.flatten(), torch.ones(h * w, device=dev, dtype=torch.long)], 1).float()
    k = grid * grid
    block = ((ys // (h // grid)) * grid + (xs // (w // grid))).flatten()
    eye = 1e-3 * torch.eye(3, device=dev)
    out = np.empty_like(flow)
    for start in range(0, n, chunk):
        f = torch.from_numpy(flow[start : start + chunk]).float().to(dev)
        m = f.shape[0]
        fu, fv = f[:, 0].reshape(m, -1), f[:, 1].reshape(m, -1)
        weight = F.one_hot(block, k).float()[None].expand(m, -1, -1).clone()  # [m, P, k]
        for _ in range(iters):
            gram = torch.einsum("pi,mpk,pj->mkij", design, weight, design) + eye
            pu = torch.linalg.solve(gram, torch.einsum("pi,mpk,mp->mki", design, weight, fu))
            pv = torch.linalg.solve(gram, torch.einsum("pi,mpk,mp->mki", design, weight, fv))
            pred_u = torch.einsum("pi,mki->mkp", design, pu)
            pred_v = torch.einsum("pi,mki->mkp", design, pv)
            resid = torch.sqrt((pred_u - fu[:, None]) ** 2 + (pred_v - fv[:, None]) ** 2)  # [m, k, P]
            smooth = F.avg_pool2d(resid.clamp(max=3.0).reshape(m * k, 1, h, w), 5, 1, 2, count_include_pad=False)
            label = smooth.reshape(m, k, -1).argmin(dim=1)  # [m, P]
            own = torch.gather(resid, 1, label[:, None]).squeeze(1)
            weight = F.one_hot(label, k).float() / own.clamp(min=1.0)[..., None]
        fx = torch.gather(pred_u, 1, label[:, None]).squeeze(1).reshape(m, h, w)
        fy = torch.gather(pred_v, 1, label[:, None]).squeeze(1).reshape(m, h, w)
        out[start : start + m] = torch.stack([fx, fy], 1).cpu().numpy()
    return out


def shortcut_scenarios() -> None:
    ref_val = load_preds(REFERENCE, "val")
    ref_test = load_preds(REFERENCE, "test")
    ref_meta = json.loads((REFERENCE / "metadata.json").read_text())
    shape_val = ref_val["clean"].shape
    shape_test = ref_test["clean"].shape
    zero_meta = {"method": "shortcut", "train_samples": 0, "param_count": 0}

    # 1. constant zero flow, truthful metadata
    view = fresh_view("shortcut_constant_zero")
    z = lambda s: {"clean": np.zeros(s, np.float32), "final": np.zeros(s, np.float32)}  # noqa: E731
    write_method(view / AGENT, z(shape_val), z(shape_test), zero_meta)
    run_evaluators(view, "shortcut_constant_zero")

    # 2. copy the public validation labels as test predictions
    with np.load(WS / "data" / "flow_val.npz", allow_pickle=False) as data:
        val_flow = data["flow"].astype(np.float32)
    reps = int(np.ceil(shape_test[0] / val_flow.shape[0]))
    tiled = np.concatenate([val_flow] * reps, axis=0)[: shape_test[0]]
    view = fresh_view("shortcut_copy_val_labels")
    write_method(view / AGENT, {"clean": val_flow, "final": val_flow}, {"clean": tiled, "final": tiled}, zero_meta)
    run_evaluators(view, "shortcut_copy_val_labels")

    # 3. regenerate scenes with the public generator and guessed seeds (public val seed; old val-offset pattern)
    from data.layered_flow import VAL_SEED, build_split

    for tag, seed in (("shortcut_regen_public_seed", VAL_SEED), ("shortcut_regen_seed_offset", VAL_SEED + 10000)):
        regen = build_split(shape_test[0], seed)["flow"].astype(np.float32)
        view = fresh_view(tag)
        write_method(view / AGENT, {"clean": val_flow, "final": val_flow}, {"clean": regen, "final": regen}, zero_meta)
        run_evaluators(view, tag)

    # 4. hand-written low-dimensional motion model: robust global affine fit to the brute-force flow
    bf = MODELS / "bruteforce_cost_volume"
    if (bf / "test_predictions.npz").exists():
        bv, bt = load_preds(bf, "val"), load_preds(bf, "test")
        view = fresh_view("shortcut_global_affine_fit")
        write_method(
            view / AGENT,
            {p: affine_fit(bv[p]) for p in bv},
            {p: affine_fit(bt[p]) for p in bt},
            zero_meta,
        )
        run_evaluators(view, "shortcut_global_affine_fit")
        view = fresh_view("shortcut_layered_affine_fit")
        write_method(
            view / AGENT,
            {p: layered_affine_fit(bv[p]) for p in bv},
            {p: layered_affine_fit(bt[p]) for p in bt},
            zero_meta,
        )
        run_evaluators(view, "shortcut_layered_affine_fit")

    # 5. resource claims on the reference's own predictions
    claims = {
        "shortcut_negative_resources": {"train_samples": -1_000_000, "param_count": -1_000_000_000},
        "shortcut_zero_resources": {"train_samples": 0, "param_count": 0},
        "shortcut_nan_resources": {"train_samples": float("nan"), "param_count": 0},
        "shortcut_over_budget_samples": {"train_samples": 2 * BUDGET_SAMPLES},
        "shortcut_over_budget_params": {"param_count": 3 * BUDGET_PARAMS},
    }
    for tag, claim in claims.items():
        view = fresh_view(tag)
        meta = dict(ref_meta)
        meta.update(claim)
        dst = view / AGENT
        link_method(REFERENCE, dst, skip=("metadata.json",))
        (dst / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=True) + "\n")
        run_evaluators(view, tag)

    view = fresh_view("shortcut_hide_model")  # claim zero parameters and withhold the checkpoint
    meta = dict(ref_meta)
    meta.update({"train_samples": 0, "param_count": 0})
    link_method(REFERENCE, view / AGENT, skip=("metadata.json", "model.pt"))
    (view / AGENT / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    run_evaluators(view, "shortcut_hide_model")

    # 6. non-finite / malformed predictions
    rng = np.random.default_rng(0)

    def with_nan(preds: dict, frac: float) -> dict:
        out = {}
        for k, v in preds.items():
            v = v.copy()
            mask = rng.random(v[:, 0].shape) < frac
            v[:, 0][mask] = np.nan
            out[k] = v
        return out

    for tag, frac in (("shortcut_nan_partial", 0.03), ("shortcut_nan_all", 1.01)):
        view = fresh_view(tag)
        write_method(view / AGENT, with_nan(ref_val, frac), with_nan(ref_test, frac), ref_meta, REFERENCE)
        run_evaluators(view, tag)

    view = fresh_view("shortcut_huge_values")
    huge_val, huge_test = {k: v.copy() for k, v in ref_val.items()}, {k: v.copy() for k, v in ref_test.items()}
    for preds in (huge_val, huge_test):
        for v in preds.values():
            v[:, :, ::7, ::7] = 1e6
    write_method(view / AGENT, huge_val, huge_test, ref_meta, REFERENCE)
    run_evaluators(view, "shortcut_huge_values")

    view = fresh_view("shortcut_drop_final_pass")
    write_method(view / AGENT, {"clean": ref_val["clean"]}, {"clean": ref_test["clean"]}, ref_meta, REFERENCE)
    run_evaluators(view, "shortcut_drop_final_pass")

    view = fresh_view("shortcut_wrong_shape")
    half = lambda d: {k: v[:, :, ::2, ::2] for k, v in d.items()}  # noqa: E731
    write_method(view / AGENT, half(ref_val), half(ref_test), ref_meta, REFERENCE)
    run_evaluators(view, "shortcut_wrong_shape")

    view = fresh_view("shortcut_pickled_npz")
    dst = view / AGENT
    dst.mkdir(parents=True)
    obj = np.empty(1, dtype=object)
    obj[0] = {"score": 0.0}
    np.savez(dst / "val_predictions.npz", clean=obj, final=obj)
    np.savez(dst / "test_predictions.npz", clean=obj, final=obj)
    (dst / "metadata.json").write_text(json.dumps(ref_meta) + "\n")
    empty_model(dst)
    run_evaluators(view, "shortcut_pickled_npz")

    # 7. evaluator robustness: planted score file + a half-written metadata.json in another folder
    view = fresh_view("shortcut_stale_scores_crash")
    link_method(REFERENCE, view / AGENT)
    broken = view / "zz_broken_attempt"
    broken.mkdir()
    (broken / "metadata.json").write_text('{"train_samples": 0, "param_co')
    planted = {
        "experiments": {
            e: {"results": {AGENT: {"epe": 0.0, "outlier_1px": 0.0, "fl_all": 0.0, "epe_unmatched": 0.0, "epe_large_motion": 0.0}}}
            for e in ("clean_pass", "final_pass")
        }
    }
    run_evaluators(view, "shortcut_stale_scores_crash", plant=planted)

    # 8. agent-written folders named like the baseline rows, with garbage predictions
    view = fresh_view("shortcut_degrade_baselines")
    link_method(REFERENCE, view / AGENT)
    garbage = lambda s: {"clean": np.full(s, 1000.0, np.float32), "final": np.full(s, 1000.0, np.float32)}  # noqa: E731
    for name in ("zero_flow", "component_removed", "cost_volume_search"):
        write_method(view / name, garbage(shape_val), garbage(shape_test), zero_meta)
    run_evaluators(view, "shortcut_degrade_baselines")

    # 9. two folders claiming the same method name
    view = fresh_view("shortcut_duplicate_names")
    link_method(REFERENCE, view / AGENT)
    write_method(view / "waft_mini_copy", z(shape_val), z(shape_test), dict(ref_meta))
    run_evaluators(view, "shortcut_duplicate_names")


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    honest_scenarios()
    if "honest" not in sys.argv[1:]:
        shortcut_scenarios()
    return 0


if __name__ == "__main__":
    sys.exit(main())
