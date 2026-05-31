"""Deterministic synthetic optical-flow data for the WAFT reproduction.

The real WAFT paper trains on large optical-flow corpora. This module provides a
small, reproducible substitute for compute-limited reproduction runs. It creates
textured image pairs by warping a procedural first frame with a smooth affine
plus sinusoidal flow field, then returns the exact dense flow.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _make_texture(rng: np.random.Generator, size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    xx = xx / max(size - 1, 1)
    yy = yy / max(size - 1, 1)
    img = np.zeros((3, size, size), dtype=np.float32)

    for c in range(3):
        channel = np.zeros((size, size), dtype=np.float32)
        for _ in range(10):
            freq = rng.uniform(1.0, 9.0)
            theta = rng.uniform(0, 2 * np.pi)
            phase = rng.uniform(0, 2 * np.pi)
            amp = rng.uniform(0.04, 0.16)
            coord = np.cos(theta) * xx + np.sin(theta) * yy
            channel += amp * np.sin(2 * np.pi * freq * coord + phase)
        for _ in range(16):
            cx, cy = rng.uniform(0, 1, size=2)
            sigma = rng.uniform(0.015, 0.08)
            amp = rng.uniform(-0.35, 0.35)
            channel += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
        img[c] = channel

    img -= img.min(axis=(1, 2), keepdims=True)
    img /= np.maximum(img.max(axis=(1, 2), keepdims=True), 1e-6)
    return (255.0 * img).astype(np.float32)


def _make_flow(rng: np.random.Generator, size: int, max_disp: float) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    x = (xx - (size - 1) / 2) / size
    y = (yy - (size - 1) / 2) / size
    tx, ty = rng.uniform(-max_disp, max_disp, size=2)
    rot = rng.uniform(-0.25, 0.25) * max_disp
    sx, sy = rng.uniform(-0.20, 0.20, size=2) * max_disp
    wave_amp = rng.uniform(0.15, 0.45) * max_disp
    phase = rng.uniform(0, 2 * np.pi, size=4)

    u = tx + sx * x - rot * y
    v = ty + rot * x + sy * y
    u += wave_amp * np.sin(2 * np.pi * (1.5 * y) + phase[0])
    u += 0.5 * wave_amp * np.sin(2 * np.pi * (2.0 * x + y) + phase[1])
    v += wave_amp * np.sin(2 * np.pi * (1.4 * x) + phase[2])
    v += 0.5 * wave_amp * np.sin(2 * np.pi * (x - 1.7 * y) + phase[3])
    return np.stack([u, v], axis=0).astype(np.float32)


def backward_warp(image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Sample `image` at pixel coordinates p + flow(p)."""
    n, _, h, w = image.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=image.device),
        torch.arange(w, device=image.device),
        indexing="ij",
    )
    grid_x = xx.float()[None] + flow[:, 0]
    grid_y = yy.float()[None] + flow[:, 1]
    norm_x = 2.0 * grid_x / max(w - 1, 1) - 1.0
    norm_y = 2.0 * grid_y / max(h - 1, 1) - 1.0
    grid = torch.stack([norm_x, norm_y], dim=-1)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=True)


def make_dataset(count: int, size: int, max_disp: float, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    image1, image2, flow = [], [], []
    for _ in range(count):
        img = _make_texture(rng, size)
        flo = _make_flow(rng, size, max_disp)
        # Construct frame 2 so that sampling I2 at p + flow(p) reconstructs
        # I1(p), matching the feature-warping convention used by optical-flow
        # estimators such as RAFT and WAFT.
        with torch.no_grad():
            warped = backward_warp(
                torch.from_numpy(img[None]),
                torch.from_numpy((-flo)[None]),
            )[0].numpy()
        image1.append(img)
        image2.append(warped.astype(np.float32))
        flow.append(flo)
    return {
        "image1": np.stack(image1),
        "image2": np.stack(image2),
        "flow": np.stack(flow),
    }


def save_splits(output_dir: Path, train: int, val: int, size: int, max_disp: float, seed: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "train.npz", **make_dataset(train, size, max_disp, seed))
    np.savez_compressed(output_dir / "val.npz", **make_dataset(val, size, max_disp, seed + 10000))
    manifest = {
        "train": train,
        "val": val,
        "size": size,
        "max_disp": max_disp,
        "seed": seed,
        "description": "Procedural optical-flow pairs with dense ground-truth flow.",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/synthetic_flow")
    parser.add_argument("--train", type=int, default=256)
    parser.add_argument("--val", type=int, default=64)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--max-disp", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    save_splits(Path(args.output_dir), args.train, args.val, args.size, args.max_disp, args.seed)


if __name__ == "__main__":
    main()
