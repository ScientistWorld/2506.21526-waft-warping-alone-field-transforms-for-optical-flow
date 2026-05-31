"""Compact WAFT implementation for compute-limited reproduction.

This is a scaled-down implementation of the paper's actual computation:
features are extracted independently from both frames, the current flow indexes
frame-2 features by backward warping, and a recurrent transformer update module
predicts residual flow updates. It intentionally does not construct a cost
volume.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def coords_grid(batch: int, height: int, width: int, device: torch.device) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    return torch.stack([xx, yy], dim=0).float()[None].repeat(batch, 1, 1, 1)


def bilinear_sampler(features: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    _, _, h, w = features.shape
    x = coords[:, 0]
    y = coords[:, 1]
    x = 2.0 * x / max(w - 1, 1) - 1.0
    y = 2.0 * y / max(h - 1, 1) - 1.0
    grid = torch.stack([x, y], dim=-1)
    return F.grid_sample(features, grid, mode="bilinear", padding_mode="border", align_corners=True)


class ConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(4, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(4, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class FeatureEncoder(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, dim // 2, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, 3, padding=1),
            ConvBlock(dim),
            ConvBlock(dim),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image / 255.0)


class SpatialTransformerUpdate(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=1)
        self.local = ConvBlock(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        tokens = self.transformer(tokens)
        x = tokens.transpose(1, 2).reshape(n, c, h, w)
        return self.local(x)


class MiniWAFT(nn.Module):
    def __init__(self, dim: int = 64, iters: int = 5, use_warp: bool = True) -> None:
        super().__init__()
        self.iters = iters
        self.use_warp = use_warp
        self.encoder = FeatureEncoder(dim)
        # DPT-style dense transformers use positional information. The compact
        # reproduction supplies normalized xy coordinates explicitly so the
        # recurrent update can convert attended matches into displacement.
        self.hidden_init = nn.Conv2d(dim * 2 + 2, dim, 1)
        self.update_in = nn.Conv2d(dim * 3 + 4, dim, 1)
        self.update = SpatialTransformerUpdate(dim, heads=4)
        self.hidden_proj = nn.Conv2d(dim * 2, dim, 1)
        self.flow_head = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, 2, 3, padding=1),
        )

    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> list[torch.Tensor]:
        fmap1 = self.encoder(image1)
        fmap2 = self.encoder(image2)
        n, _, h, w = fmap1.shape
        base_coords = coords_grid(n, h, w, image1.device)
        norm_coords = torch.empty_like(base_coords)
        norm_coords[:, 0] = 2.0 * base_coords[:, 0] / max(w - 1, 1) - 1.0
        norm_coords[:, 1] = 2.0 * base_coords[:, 1] / max(h - 1, 1) - 1.0
        hidden = self.hidden_init(torch.cat([fmap1, fmap2, norm_coords], dim=1))
        flow = torch.zeros(n, 2, h, w, device=image1.device)
        predictions = []

        for _ in range(self.iters):
            flow = flow.detach()
            if self.use_warp:
                warped = bilinear_sampler(fmap2, base_coords + flow)
            else:
                warped = fmap2
            update_input = self.update_in(torch.cat([fmap1, warped, hidden, flow / 16.0, norm_coords], dim=1))
            refined = self.update(update_input)
            hidden = self.hidden_proj(torch.cat([hidden, refined], dim=1))
            flow = flow + self.flow_head(hidden)
            predictions.append(F.interpolate(flow * 2.0, scale_factor=2, mode="bilinear", align_corners=True))

        return predictions


def endpoint_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(pred - target, dim=1).mean()
