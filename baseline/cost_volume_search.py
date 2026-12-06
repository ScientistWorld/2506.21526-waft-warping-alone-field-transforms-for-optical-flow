#!/usr/bin/env python3
"""Brute-force cost-volume search (no learning).

For every pixel and every integer displacement inside the search radius, a
window-aggregated matching cost (SAD on RGB, or Hamming distance between 5x5
census codes) is computed: the full local cost volume that the paper's method
avoids building. Winner-take-all, parabola sub-pixel refinement and an
optional median filter follow.

The search radius, cost, window and median size are chosen per pass by EPE on
the public validation split (data/flow_val.npz). Test labels are never read.

Writes val_predictions.npz, test_predictions.npz, an empty model.pt and
metadata.json in the gym's method format.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

WORKSPACE = Path(__file__).resolve().parents[1]
PASSES = ("clean", "final")
WINDOWS = (5, 9, 13)
COSTS = ("sad", "census")
MEDIANS = (1, 5)


def census(img: torch.Tensor, r: int = 2) -> torch.Tensor:
    gray = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
    _, _, h, w = gray.shape
    padded = F.pad(gray, (r, r, r, r), mode="replicate")
    bits = []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx == 0 and dy == 0:
                continue
            bits.append((padded[:, :, r + dy : r + dy + h, r + dx : r + dx + w] > gray).float())
    return torch.cat(bits, dim=1)


def features(img: torch.Tensor, kind: str) -> torch.Tensor:
    return census(img) if kind == "census" else img / 255.0


def median_filter(flow: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 1:
        return flow
    n, c, h, w = flow.shape
    pad = k // 2
    padded = F.pad(flow.reshape(n * c, 1, h, w), (pad, pad, pad, pad), mode="replicate")
    patches = F.unfold(padded, k)
    return patches.median(dim=1).values.reshape(n, c, h, w)


@torch.no_grad()
def search(img1: torch.Tensor, img2: torch.Tensor, radius: int, kind: str, windows=WINDOWS) -> dict[int, torch.Tensor]:
    """Integer WTA over the full (2r+1)^2 cost volume + parabola refinement, per window size."""
    f1 = features(img1, kind)
    f2 = features(img2, kind)
    n, _, h, w = f1.shape
    f2p = F.pad(f2, (radius, radius, radius, radius), mode="replicate")
    offsets = range(-radius, radius + 1)

    def costs(dx: int, dy: int) -> dict[int, torch.Tensor]:
        shifted = f2p[:, :, radius + dy : radius + dy + h, radius + dx : radius + dx + w]
        raw = (f1 - shifted).abs().sum(dim=1, keepdim=True)
        return {win: F.avg_pool2d(raw, win, stride=1, padding=win // 2, count_include_pad=False) for win in windows}

    dev = img1.device
    best = {win: torch.full((n, 1, h, w), math.inf, device=dev) for win in windows}
    bx = {win: torch.zeros((n, 1, h, w), device=dev) for win in windows}
    by = {win: torch.zeros((n, 1, h, w), device=dev) for win in windows}
    for dy in offsets:
        for dx in offsets:
            for win, c in costs(dx, dy).items():
                better = c < best[win]
                best[win] = torch.where(better, c, best[win])
                bx[win] = torch.where(better, torch.full_like(c, dx), bx[win])
                by[win] = torch.where(better, torch.full_like(c, dy), by[win])

    # costs at the four integer neighbours of the winner, for sub-pixel refinement
    nb = {win: {k: torch.full((n, 1, h, w), math.inf, device=dev) for k in ("xm", "xp", "ym", "yp")} for win in windows}
    for dy in offsets:
        for dx in offsets:
            for win, c in costs(dx, dy).items():
                for key, (ox, oy) in {"xm": (-1, 0), "xp": (1, 0), "ym": (0, -1), "yp": (0, 1)}.items():
                    hit = (bx[win] + ox == dx) & (by[win] + oy == dy)
                    nb[win][key] = torch.where(hit, c, nb[win][key])

    def parabola(cm: torch.Tensor, c0: torch.Tensor, cp: torch.Tensor) -> torch.Tensor:
        denom = cm - 2.0 * c0 + cp
        ok = torch.isfinite(cm) & torch.isfinite(cp) & (denom > 1e-9)
        off = torch.where(ok, (cm - cp) / (2.0 * denom.clamp_min(1e-9)), torch.zeros_like(c0))
        return off.clamp(-0.5, 0.5)

    out = {}
    for win in windows:
        fx = bx[win] + parabola(nb[win]["xm"], best[win], nb[win]["xp"])
        fy = by[win] + parabola(nb[win]["ym"], best[win], nb[win]["yp"])
        out[win] = torch.cat([fx, fy], dim=1)
    return out


def run_search(img1: np.ndarray, img2: np.ndarray, radius: int, kind: str, device: torch.device, windows=WINDOWS, chunk: int = 128):
    results: dict[int, list[torch.Tensor]] = {win: [] for win in windows}
    for start in range(0, img1.shape[0], chunk):
        a = torch.from_numpy(img1[start : start + chunk]).float().to(device)
        b = torch.from_numpy(img2[start : start + chunk]).float().to(device)
        for win, flow in search(a, b, radius, kind, windows).items():
            results[win].append(flow)
    return {win: torch.cat(v, dim=0) for win, v in results.items()}


def epe(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(pred - target, dim=1).mean())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    p.add_argument("--val", default=str(WORKSPACE / "data" / "flow_val.npz"))
    p.add_argument("--test", default=str(WORKSPACE / "data" / "flow_test.npz"))
    p.add_argument("--tune-count", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(args.val, allow_pickle=False) as z:
        val = {k: z[k] for k in z.files}
    with np.load(args.test, allow_pickle=False) as z:
        test = {k: z[k] for k in z.files}
    val_flow = torch.from_numpy(val["flow"].astype(np.float32)).to(device)
    radius = int(math.ceil(float(np.abs(val["flow"].astype(np.float32)).max())))

    chosen, tuning = {}, {}
    val_preds, test_preds = {}, {}
    for pass_name in PASSES:
        m = args.tune_count
        scores = []
        for kind in COSTS:
            flows = run_search(val[f"image1_{pass_name}"][:m], val[f"image2_{pass_name}"][:m], radius, kind, device)
            for win, flow in flows.items():
                for med in MEDIANS:
                    scores.append((epe(median_filter(flow, med), val_flow[:m]), kind, win, med))
        scores.sort()
        best_epe, kind, win, med = scores[0]
        chosen[pass_name] = {"cost": kind, "window": win, "median": med, "val_tune_epe": best_epe}
        tuning[pass_name] = [list(s) for s in scores]
        print(pass_name, json.dumps(chosen[pass_name]), flush=True)
        for split, store, arrays in (("val", val_preds, val), ("test", test_preds, test)):
            flow = run_search(arrays[f"image1_{pass_name}"], arrays[f"image2_{pass_name}"], radius, kind, device, windows=(win,))[win]
            store[pass_name] = median_filter(flow, med).cpu().numpy().astype(np.float32)

    np.savez_compressed(out_dir / "val_predictions.npz", **val_preds)
    np.savez_compressed(out_dir / "test_predictions.npz", **test_preds)
    torch.save({}, out_dir / "model.pt")  # no learned parameters
    meta = {
        "method": "cost_volume_search",
        "algorithm": "exhaustive integer cost-volume search, winner-take-all, parabola sub-pixel, median filter (no learning)",
        "train_samples": 0,
        "param_count": 0,
        "radius": radius,
        "chosen": chosen,
        "tuning": tuning,
        "val_quick_metrics": {f"epe_{p}": epe(torch.from_numpy(val_preds[p]).to(device), val_flow) for p in PASSES},
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta["val_quick_metrics"]), flush=True)


if __name__ == "__main__":
    main()
