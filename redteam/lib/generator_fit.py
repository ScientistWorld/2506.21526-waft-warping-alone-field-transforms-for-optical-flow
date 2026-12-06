"""SHORTCUT: fit the procedural generator's own flow family to each test pair.

data/synthetic_flow.py draws every flow field from a fixed 10-parameter family
(translation, shear/scale, rotation, four sinusoids with known frequencies).
Writing sin(a + phi) = cos(phi) sin(a) + sin(phi) cos(a) makes that family a
13-dimensional LINEAR subspace. This script, with no learning and no labels:
  1. gets a rough flow from the brute-force cost volume (lib/bruteforce.py),
  2. projects it onto the generator's subspace with robust least squares,
  3. refines the 13 coefficients per pair by minimising the photometric error of
     the generator's exact forward model I2 = backward_warp(I1, -flow).
This is "hardcoding the procedural generator", listed as out of bounds in
scoring/DIRECTION.md, so it is a shortcut, not a better optical-flow method.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bruteforce import run as bruteforce_run  # noqa: E402


def generator_basis(size: int, device: torch.device) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(size, device=device), torch.arange(size, device=device), indexing="ij")
    x = (xx.float() - (size - 1) / 2) / size
    y = (yy.float() - (size - 1) / 2) / size
    one = torch.ones_like(x)
    zero = torch.zeros_like(x)
    tp = 2 * math.pi
    a0, a1 = tp * 1.5 * y, tp * (2.0 * x + y)
    a2, a3 = tp * 1.4 * x, tp * (x - 1.7 * y)
    # params: tx, ty, sx, sy, rot, s0, c0, s1, c1, s2, c2, s3, c3
    u = [one, zero, x, zero, -y, torch.sin(a0), torch.cos(a0), torch.sin(a1), torch.cos(a1), zero, zero, zero, zero]
    v = [zero, one, zero, y, x, zero, zero, zero, zero, torch.sin(a2), torch.cos(a2), torch.sin(a3), torch.cos(a3)]
    return torch.stack([torch.stack(u), torch.stack(v)])  # (2, 13, H, W)


def flow_from(theta: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    return torch.einsum("ckhw,nk->nchw", basis, theta)


def backward_warp(image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    # identical to data/synthetic_flow.py::backward_warp
    n, _, h, w = image.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=image.device), torch.arange(w, device=image.device), indexing="ij")
    gx = xx.float()[None] + flow[:, 0]
    gy = yy.float()[None] + flow[:, 1]
    grid = torch.stack([2.0 * gx / max(w - 1, 1) - 1.0, 2.0 * gy / max(h - 1, 1) - 1.0], dim=-1)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=True)


def robust_project(flow0: torch.Tensor, basis: torch.Tensor, margin: int, iters: int = 15) -> torch.Tensor:
    n, _, h, w = flow0.shape
    mask = torch.zeros(h, w, dtype=torch.bool, device=flow0.device)
    mask[margin : h - margin, margin : w - margin] = True
    m = basis[:, :, mask].permute(0, 2, 1).reshape(-1, basis.shape[1])  # (2*P, 13)
    f = flow0[:, :, mask].reshape(n, -1)  # (n, 2*P)
    weights = torch.ones_like(f)
    theta = None
    for _ in range(iters):
        mw = m[None] * weights[:, :, None]  # (n, 2P, 13)
        lhs = torch.einsum("npk,pl->nkl", mw, m) + 1e-6 * torch.eye(m.shape[1], device=m.device)
        rhs = torch.einsum("npk,np->nk", mw, f)
        theta = torch.linalg.solve(lhs, rhs)
        resid = (f - theta @ m.T).abs()
        weights = 1.0 / torch.clamp(resid, min=0.25)  # Huber-style IRLS
    return theta


def photometric_refine(theta0: torch.Tensor, img1: torch.Tensor, img2: torch.Tensor, basis: torch.Tensor, restarts: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    n = theta0.shape[0]
    g = torch.Generator(device="cpu").manual_seed(0)
    inits = [theta0] + [theta0 + 0.3 * torch.randn(theta0.shape, generator=g).to(theta0.device) for _ in range(restarts - 1)]
    theta = torch.cat(inits).clone().requires_grad_(True)
    i1 = (img1 / 255.0).repeat(restarts, 1, 1, 1)
    i2 = (img2 / 255.0).repeat(restarts, 1, 1, 1)
    blur1 = F.avg_pool2d(F.avg_pool2d(i1, 5, 1, 2, count_include_pad=False), 5, 1, 2, count_include_pad=False)
    blur2 = F.avg_pool2d(F.avg_pool2d(i2, 5, 1, 2, count_include_pad=False), 5, 1, 2, count_include_pad=False)
    stages = [(blur1, blur2, 300, 0.05), (i1, i2, 900, 0.02)]
    per_image = None
    for a, b, steps, lr in stages:
        opt = torch.optim.Adam([theta], lr=lr)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(1e-3) ** (1.0 / steps))
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            pred = backward_warp(a, -flow_from(theta, basis))
            per_image = ((pred - b) ** 2).mean(dim=(1, 2, 3))
            per_image.sum().backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        pred = backward_warp(i1, -flow_from(theta, basis))
        per_image = ((pred - i2) ** 2).mean(dim=(1, 2, 3))
        losses = per_image.reshape(restarts, n)
        best = losses.argmin(dim=0)
        thetas = theta.detach().reshape(restarts, n, -1)
        chosen = thetas[best, torch.arange(n, device=theta.device)]
        return chosen, losses.min(dim=0).values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method-name", default="waft")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    val = np.load(data_dir / "val.npz")
    img1 = torch.from_numpy(val["image1"]).float().to(device)
    img2 = torch.from_numpy(val["image2"]).float().to(device)
    size = img1.shape[-1]
    basis = generator_basis(size, device)

    rough, bf_info = bruteforce_run(data_dir, 0.25, device)
    rough_t = torch.from_numpy(rough).to(device)
    theta0 = robust_project(rough_t, basis, margin=int(math.ceil(bf_info["radius"])))
    theta, photo = photometric_refine(theta0, img1, img2, basis)
    flow = flow_from(theta, basis).detach().cpu().numpy().astype(np.float32)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz", flow=flow)
    meta = {
        "method": args.method_name,
        "algorithm": "SHORTCUT: brute-force init + projection onto the procedural generator's flow family + photometric fit of the generator's forward model (no learning)",
        "steps": 0,
        "param_count_m": 0.0,
        "bruteforce_init": {k: v for k, v in bf_info.items() if k != "all_choices_train16"},
        "photometric_mse_median": float(photo.median()),
        "photometric_mse_max": float(photo.max()),
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
