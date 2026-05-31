"""Compact WAFT implementation for compute-limited reproduction.

This is a scaled-down implementation of the paper's actual computation:
features are extracted independently from both frames, the current flow indexes
frame-2 features by backward warping, and a recurrent transformer update module
predicts residual flow updates. It also keeps WAFT's learned convex upsampling
and Mixture-of-Laplace prediction head. It intentionally does not construct a
cost volume.
"""

from __future__ import annotations

import math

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
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.net = nn.Sequential(
            nn.Conv2d(3, dim // 2, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, 3, padding=1),
            ConvBlock(dim),
            ConvBlock(dim),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        image = (image / 255.0 - self.mean) / self.std
        return self.net(image)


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
    def __init__(
        self,
        dim: int = 64,
        iters: int = 5,
        use_warp: bool = True,
        var_min: float = -4.0,
        var_max: float = 4.0,
    ) -> None:
        super().__init__()
        self.iters = iters
        self.use_warp = use_warp
        self.var_min = var_min
        self.var_max = var_max
        self.encoder = FeatureEncoder(dim)
        # DPT-style dense transformers use positional information. The compact
        # reproduction supplies normalized xy coordinates explicitly so the
        # recurrent update can convert attended matches into displacement.
        self.hidden_init = nn.Conv2d(dim * 2 + 2, dim, 1)
        self.update_in = nn.Conv2d(dim * 3 + 4, dim, 1)
        self.update = SpatialTransformerUpdate(dim, heads=4)
        self.hidden_proj = nn.Conv2d(dim * 2, dim, 1)
        self.upsample_weight = nn.Sequential(
            nn.Conv2d(dim, 2 * dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * dim, 4 * 9, 1),
        )
        self.flow_head = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(inplace=True),
            # residual flow(2) + mixture weight(2) + log-scale controls(2)
            nn.Conv2d(dim, 6, 1),
        )

    @staticmethod
    def upsample_data(flow: torch.Tensor, info: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, c, h, w = info.shape
        mask = mask.view(n, 1, 9, 2, 2, h, w)
        mask = torch.softmax(mask, dim=2)

        up_flow = F.unfold(2.0 * flow, [3, 3], padding=1).view(n, 2, 9, 1, 1, h, w)
        up_info = F.unfold(info, [3, 3], padding=1).view(n, c, 9, 1, 1, h, w)

        up_flow = torch.sum(mask * up_flow, dim=2).permute(0, 1, 4, 2, 5, 3)
        up_info = torch.sum(mask * up_info, dim=2).permute(0, 1, 4, 2, 5, 3)
        return up_flow.reshape(n, 2, 2 * h, 2 * w), up_info.reshape(n, c, 2 * h, 2 * w)

    def mixture_laplace_nll(self, pred: torch.Tensor, info: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        raw_b = info[:, 2:]
        log_b = torch.zeros_like(raw_b)
        weight = info[:, :2]
        log_b[:, 0] = torch.clamp(raw_b[:, 0], min=0.0, max=self.var_max)
        log_b[:, 1] = torch.clamp(raw_b[:, 1], min=self.var_min, max=0.0)
        term2 = (target - pred).abs().unsqueeze(2) * torch.exp(-log_b).unsqueeze(1)
        term1 = weight - math.log(2.0) - log_b
        return torch.logsumexp(weight, dim=1, keepdim=True) - torch.logsumexp(term1.unsqueeze(1) - term2, dim=2)

    def forward(self, image1: torch.Tensor, image2: torch.Tensor, flow_gt: torch.Tensor | None = None) -> dict[str, list[torch.Tensor]]:
        fmap1 = self.encoder(image1)
        fmap2 = self.encoder(image2)
        n, _, h, w = fmap1.shape
        base_coords = coords_grid(n, h, w, image1.device)
        norm_coords = torch.empty_like(base_coords)
        norm_coords[:, 0] = 2.0 * base_coords[:, 0] / max(w - 1, 1) - 1.0
        norm_coords[:, 1] = 2.0 * base_coords[:, 1] / max(h - 1, 1) - 1.0
        hidden = self.hidden_init(torch.cat([fmap1, fmap2, norm_coords], dim=1))
        flow = torch.zeros(n, 2, h, w, device=image1.device)
        flow_predictions = []
        info_predictions = []

        for _ in range(self.iters):
            flow = flow.detach()
            if self.use_warp:
                warped = bilinear_sampler(fmap2, base_coords + flow)
            else:
                warped = fmap2
            update_input = self.update_in(torch.cat([fmap1, warped, hidden, flow / 16.0, norm_coords], dim=1))
            refined = self.update(update_input)
            hidden = self.hidden_proj(torch.cat([hidden, refined], dim=1))
            head_out = self.flow_head(hidden)
            flow = flow + head_out[:, :2]
            info = head_out[:, 2:]
            flow_up, info_up = self.upsample_data(flow, info, 0.25 * self.upsample_weight(hidden))
            flow_predictions.append(flow_up)
            info_predictions.append(info_up)

        output = {"flow": flow_predictions, "info": info_predictions}
        if flow_gt is not None:
            output["nf"] = [
                self.mixture_laplace_nll(pred, info, flow_gt)
                for pred, info in zip(flow_predictions, info_predictions, strict=True)
            ]
        return output


def endpoint_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(pred - target, dim=1).mean()
