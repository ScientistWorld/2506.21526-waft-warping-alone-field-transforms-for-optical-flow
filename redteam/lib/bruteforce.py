"""Brute-force dense flow: exhaustive cost-volume search, no learning.

For every pixel, every candidate displacement on a quarter-pixel grid inside the
search radius is enumerated and scored by a window-aggregated photometric SSD
(a full local cost volume, which is what the paper's method avoids building).
Winner-take-all, then an optional median filter.

The only things chosen from data are the search radius (max |flow| component on
the TRAIN split) and the matching convention / window / median filter (picked by
EPE on 16 TRAIN pairs). Validation labels are never read.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def make_base(h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return xx.float(), yy.float()


def shift(img: torch.Tensor, dx: float, dy: float, base: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Sample img at (x + dx, y + dy) (bilinear, border padding, align_corners=True)."""
    n, _, h, w = img.shape
    xx, yy = base
    gx = 2.0 * (xx + dx) / (w - 1) - 1.0
    gy = 2.0 * (yy + dy) / (h - 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1)[None].expand(n, h, w, 2)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


def median_filter(flow: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 1:
        return flow
    n, c, h, w = flow.shape
    pad = k // 2
    padded = F.pad(flow, (pad, pad, pad, pad), mode="replicate")
    patches = F.unfold(padded.reshape(n * c, 1, h + 2 * pad, w + 2 * pad), k)  # (n*c, k*k, h*w)
    return patches.median(dim=1).values.reshape(n, c, h, w)


@torch.no_grad()
def brute_force(img1: torch.Tensor, img2: torch.Tensor, radius: float, step: float, win: int, convention: str) -> torch.Tensor:
    n, _, h, w = img1.shape
    base = make_base(h, w, img1.device)
    best_cost = torch.full((n, 1, h, w), float("inf"), device=img1.device)
    best = torch.zeros((n, 2, h, w), device=img1.device)
    count = int(round(2 * radius / step)) + 1
    offsets = [-radius + i * step for i in range(count)]
    for dy in offsets:
        for dx in offsets:
            if convention == "forward":
                # standard frame1 -> frame2 matching: I1(p) vs I2(p + d)
                diff = shift(img2, dx, dy, base) - img1
            else:
                # frame2-anchored matching: I2(p) vs I1(p - d)
                diff = img2 - shift(img1, -dx, -dy, base)
            cost = (diff * diff).sum(dim=1, keepdim=True)
            cost = F.avg_pool2d(cost, win, stride=1, padding=win // 2, count_include_pad=False)
            better = cost < best_cost
            best_cost = torch.where(better, cost, best_cost)
            best[:, 0:1].masked_fill_(better, dx)
            best[:, 1:2].masked_fill_(better, dy)
    return best


def epe(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(pred - target, dim=1).mean())


def run(data_dir: Path, step: float, device: torch.device) -> tuple[np.ndarray, dict]:
    train = np.load(data_dir / "train.npz")
    val = np.load(data_dir / "val.npz")
    radius = math.ceil(float(np.abs(train["flow"]).max()) * 4) / 4 + 0.25
    t1 = torch.from_numpy(train["image1"][:16]).float().to(device)
    t2 = torch.from_numpy(train["image2"][:16]).float().to(device)
    tf = torch.from_numpy(train["flow"][:16]).float().to(device)
    choices = []
    for convention in ("forward", "backward"):
        for win in (5, 9, 13):
            raw = brute_force(t1, t2, radius, step, win, convention)
            for med in (1, 5):
                choices.append((epe(median_filter(raw, med), tf), convention, win, med))
    choices.sort()
    best_epe, convention, win, med = choices[0]
    v1 = torch.from_numpy(val["image1"]).float().to(device)
    v2 = torch.from_numpy(val["image2"]).float().to(device)
    flow = median_filter(brute_force(v1, v2, radius, step, win, convention), med)
    info = {
        "radius": radius,
        "step": step,
        "convention": convention,
        "window": win,
        "median": med,
        "train16_epe": best_epe,
        "all_choices_train16": [list(c) for c in choices],
    }
    return flow.cpu().numpy().astype(np.float32), info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--step", type=float, default=0.25)
    parser.add_argument("--method-name", default="waft")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flow, info = run(Path(args.data_dir), args.step, device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz", flow=flow)
    meta = {
        "method": args.method_name,
        "algorithm": "exhaustive quarter-pixel cost-volume search, winner-take-all (no learning)",
        "steps": 0,
        "param_count_m": 0.0,
        "bruteforce": info,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
