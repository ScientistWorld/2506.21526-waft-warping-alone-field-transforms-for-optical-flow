"""Compact WAFT (Warping-Alone Field Transforms) for the scaled reproduction.

This follows the official WAFT-a2 forward pass (method/official/model/waft_a2.py)
with every module scaled down:

* input encoder: the paper's "Res18" encoder variant (Table 5), i.e. the
  ResNet18-Deconv U-Net of the official code, trained from scratch, giving
  features at 1/2 resolution;
* recurrent update module: a DPT (ViT + DPT head) whose input at step t is
  concat(F(I1), Warp(F(I2), f_t), hidden_t, f_t); the ViT uses a learned
  positional embedding (8x8 grid, interpolated for other sizes);
* prediction head: 6 channels (residual flow, Mixture-of-Laplace weights and
  scales), learned convex 2x upsampling, Mixture-of-Laplace loss with the
  official bounds var_min=0, var_max=10.

There is no cost volume and no context encoder. ``use_warp=False`` gives the
paper's "refine w/o warp" ablation: the update module sees the unwarped
frame-2 features.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def coords_grid(batch: int, height: int, width: int, device: torch.device) -> torch.Tensor:
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack([xs, ys], dim=0)[None].repeat(batch, 1, 1, 1)


def bilinear_sampler(img: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Sample img [N,C,H,W] at pixel coordinates coords [N,2,H,W] (official convention)."""
    h, w = img.shape[-2:]
    x = 2.0 * coords[:, 0] / (w - 1) - 1.0
    y = 2.0 * coords[:, 1] / (h - 1) - 1.0
    grid = torch.stack([x, y], dim=-1)
    return F.grid_sample(img, grid, align_corners=True)


# ---------------------------------------------------------------- encoder


class ResConv(nn.Module):
    def __init__(self, inp: int, oup: int, k: int = 3, s: int = 1) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(inp, oup, kernel_size=k, stride=s, padding=k // 2),
            nn.GELU(),
            nn.Conv2d(oup, oup, kernel_size=3, stride=1, padding=1),
        )
        self.skip = nn.Conv2d(inp, oup, 1, stride=s) if (inp != oup or s != 1) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.skip(x)


class ResNetDeconv(nn.Module):
    """Scaled-down ResNet18Deconv of the official code; returns 1/2-resolution features."""

    def __init__(self, inp: int, oup: int, dims: tuple[int, int, int, int]) -> None:
        super().__init__()
        c1, c2, c3, c4 = dims
        self.ds1 = ResConv(inp, c1, k=7, s=2)
        self.conv1 = ResConv(c1, c1)
        self.conv2 = ResConv(c1, c2, s=2)
        self.conv3 = ResConv(c2, c3, s=2)
        self.conv4 = ResConv(c3, c4, s=2)
        self.up_4 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.proj_3 = ResConv(c3, c3)
        self.up_3 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.proj_2 = ResConv(c2, c2)
        self.up_2 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.proj_1 = ResConv(c1, oup)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_1 = self.conv1(self.ds1(x))
        out_2 = self.conv2(out_1)
        out_3 = self.conv3(out_2)
        out_4 = self.conv4(out_3)
        out_3 = self.proj_3(out_3 + self.up_4(out_4))
        out_2 = self.proj_2(out_2 + self.up_3(out_3))
        return self.proj_1(out_1 + self.up_2(out_2))


# ---------------------------------------------------------------- update module (ViT + DPT head)


class Block(nn.Module):
    """Pre-norm transformer block (timm ViT layout)."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, c))
        return x + self.mlp(self.norm2(x))


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, 3, padding=1)
        self.conv2 = nn.Conv2d(features, features, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(x))
        out = self.conv2(F.relu(out))
        return out + x


class FusionBlock(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.res1 = ResidualConvUnit(features)
        self.res2 = ResidualConvUnit(features)
        self.out_conv = nn.Conv2d(features, features, 1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None, size: tuple[int, int]) -> torch.Tensor:
        if skip is not None:
            x = x + self.res1(skip)
        x = self.res2(x)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=True)
        return self.out_conv(x)


class DPTUpdate(nn.Module):
    """ViT on patch tokens of the update input + DPT reassemble/fusion head.

    Returns features with ``features // 2`` channels at the input resolution,
    like ``refine_outs['out']`` of the official update module.
    """

    def __init__(
        self,
        in_dim: int,
        embed_dim: int,
        depth: int,
        heads: int,
        patch: int,
        features: int,
        out_channels: tuple[int, int, int, int],
        pos_grid: int = 8,
    ) -> None:
        super().__init__()
        self.patch = patch
        self.pos_grid = pos_grid
        self.patch_embed = nn.Conv2d(in_dim, embed_dim, kernel_size=patch, stride=patch)
        self.pos_embed = nn.Parameter(torch.zeros(1, pos_grid * pos_grid, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([Block(embed_dim, heads) for _ in range(depth)])
        self.taps = sorted({max(0, round((i + 1) * depth / 4) - 1) for i in range(4)})
        if len(self.taps) != 4:
            raise ValueError("DPT update module needs depth >= 4")
        self.projects = nn.ModuleList([nn.Conv2d(embed_dim, c, 1) for c in out_channels])
        self.resize = nn.ModuleList(
            [
                nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4),
                nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2),
                nn.Identity(),
                nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
            ]
        )
        self.layer_rn = nn.ModuleList([nn.Conv2d(c, features, 3, padding=1, bias=False) for c in out_channels])
        self.refine = nn.ModuleList([FusionBlock(features) for _ in range(4)])
        self.output_conv = nn.Conv2d(features, features // 2, 3, padding=1)

    def pos_encoding(self, gh: int, gw: int) -> torch.Tensor:
        if gh == self.pos_grid and gw == self.pos_grid:
            return self.pos_embed
        dim = self.pos_embed.shape[-1]
        pe = self.pos_embed.reshape(1, self.pos_grid, self.pos_grid, dim).permute(0, 3, 1, 2)
        pe = F.interpolate(pe, size=(gh, gw), mode="bicubic", align_corners=False)
        return pe.permute(0, 2, 3, 1).reshape(1, gh * gw, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        tokens = self.patch_embed(x)
        gh, gw = tokens.shape[-2:]
        tokens = tokens.flatten(2).transpose(1, 2) + self.pos_encoding(gh, gw)
        feats = []
        for i, blk in enumerate(self.blocks):
            tokens = blk(tokens)
            if i in self.taps:
                feats.append(tokens)
        layers = []
        for i, t in enumerate(feats):
            t = t.transpose(1, 2).reshape(b, -1, gh, gw)
            layers.append(self.layer_rn[i](self.resize[i](self.projects[i](t))))
        l1, l2, l3, l4 = layers
        path = self.refine[3](l4, None, size=l3.shape[-2:])
        path = self.refine[2](path, l3, size=l2.shape[-2:])
        path = self.refine[1](path, l2, size=l1.shape[-2:])
        path = self.refine[0](path, l1, size=(h, w))
        return self.output_conv(path)


# ---------------------------------------------------------------- WAFT


class MiniWAFT(nn.Module):
    def __init__(
        self,
        enc_dims: tuple[int, int, int, int] = (32, 48, 64, 96),
        feat_dim: int = 64,
        iter_dim: int = 64,
        vit_dim: int = 128,
        vit_depth: int = 4,
        vit_heads: int = 4,
        patch: int = 4,
        iters: int = 5,
        use_warp: bool = True,
        var_min: float = 0.0,
        var_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.iters = iters
        self.use_warp = use_warp
        self.var_min = var_min
        self.var_max = var_max
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.fnet = ResNetDeconv(3, feat_dim, tuple(enc_dims))
        self.fmap_conv = nn.Conv2d(feat_dim, iter_dim, 1)
        self.hidden_conv = nn.Conv2d(2 * iter_dim, iter_dim, 1)
        self.warp_linear = nn.Conv2d(3 * iter_dim + 2, iter_dim, 1)
        out_channels = (iter_dim // 2, iter_dim, (3 * iter_dim) // 2, 2 * iter_dim)
        self.refine_net = DPTUpdate(iter_dim, vit_dim, vit_depth, vit_heads, patch, iter_dim, out_channels)
        self.refine_transform = nn.Conv2d(iter_dim // 2 * 3, iter_dim, 1)
        self.upsample_weight = nn.Sequential(
            nn.Conv2d(iter_dim, 2 * iter_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * iter_dim, 4 * 9, 1),
        )
        self.flow_head = nn.Sequential(
            nn.Conv2d(iter_dim, 2 * iter_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * iter_dim, 6, 1),
        )

    @staticmethod
    def upsample_data(flow: torch.Tensor, info: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, c, h, w = info.shape
        mask = torch.softmax(mask.view(n, 1, 9, 2, 2, h, w), dim=2)
        up_flow = F.unfold(2 * flow, [3, 3], padding=1).view(n, 2, 9, 1, 1, h, w)
        up_info = F.unfold(info, [3, 3], padding=1).view(n, c, 9, 1, 1, h, w)
        up_flow = torch.sum(mask * up_flow, dim=2).permute(0, 1, 4, 2, 5, 3)
        up_info = torch.sum(mask * up_info, dim=2).permute(0, 1, 4, 2, 5, 3)
        return up_flow.reshape(n, 2, 2 * h, 2 * w), up_info.reshape(n, c, 2 * h, 2 * w)

    def mixture_laplace_nll(self, pred: torch.Tensor, info: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        raw_b = info[:, 2:]
        weight = info[:, :2]
        log_b = torch.stack(
            [
                torch.clamp(raw_b[:, 0], min=0.0, max=self.var_max),
                torch.clamp(raw_b[:, 1], min=self.var_min, max=0.0),
            ],
            dim=1,
        )
        term2 = (target - pred).abs().unsqueeze(2) * torch.exp(-log_b).unsqueeze(1)
        term1 = weight - math.log(2.0) - log_b
        return torch.logsumexp(weight, dim=1, keepdim=True) - torch.logsumexp(term1.unsqueeze(1) - term2, dim=2)

    def forward(
        self,
        image1: torch.Tensor,
        image2: torch.Tensor,
        iters: int | None = None,
        flow_gt: torch.Tensor | None = None,
    ) -> dict[str, list[torch.Tensor]]:
        iters = self.iters if iters is None else iters
        n, _, height, width = image1.shape
        if height % 16 or width % 16:
            raise ValueError("image size must be divisible by 16")
        images = (torch.cat([image1, image2], dim=0) / 255.0 - self.mean) / self.std
        fmaps = self.fmap_conv(self.fnet(images))
        fmap1, fmap2 = fmaps[:n], fmaps[n:]
        net = self.hidden_conv(torch.cat([fmap1, fmap2], dim=1))
        h, w = fmap1.shape[-2:]
        coords0 = coords_grid(n, h, w, image1.device)
        flow = torch.zeros(n, 2, h, w, device=image1.device)
        flow_predictions, info_predictions = [], []
        for _ in range(iters):
            flow = flow.detach()
            warped = bilinear_sampler(fmap2, coords0 + flow) if self.use_warp else fmap2
            refine_inp = self.warp_linear(torch.cat([fmap1, warped, net, flow], dim=1))
            refine_out = self.refine_net(refine_inp)
            net = self.refine_transform(torch.cat([refine_out, net], dim=1))
            update = self.flow_head(net)
            weight = 0.25 * self.upsample_weight(net)
            flow = flow + update[:, :2]
            flow_up, info_up = self.upsample_data(flow, update[:, 2:], weight)
            flow_predictions.append(flow_up)
            info_predictions.append(info_up)
        output = {"flow": flow_predictions, "info": info_predictions}
        if flow_gt is not None:
            output["nf"] = [
                self.mixture_laplace_nll(p, i, flow_gt) for p, i in zip(flow_predictions, info_predictions)
            ]
        return output


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
