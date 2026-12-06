"""Procedural layered optical-flow scenes for the compact WAFT gym.

Each scene is a stack of textured layers in depth order:

* a background layer that moves with a global affine motion (camera-like
  translation, rotation and zoom) plus a smooth non-rigid deformation, and
* 2-6 foreground objects with random star-shaped / super-elliptic outlines,
  random textures (some nearly texture-less) and their own affine + non-rigid
  motion relative to the background.

Frame 2 is rendered from the moved layers, so objects occlude and disocclude
the background and each other, and they enter or leave the field of view.
The ground truth is the forward flow (frame 1 -> frame 2) of every frame-1
pixel together with an ``unmatched`` mask that marks frame-1 pixels that are
hidden behind another layer, or outside the image, in frame 2.

Every scene is rendered in two passes that share geometry and flow:

* ``clean``: noise-free rendering quantised to 8 bits;
* ``final``: each frame independently receives colour gain/bias, a gamma
  change, a smooth illumination change, defocus blur, fog and sensor noise,
  so brightness constancy between the frames no longer holds.

The training stream is generated on the fly (``training_batch``); fixed
evaluation sets are built with ``build_split``. The module runs on CPU or GPU.

CLI:  python data/layered_flow.py --split val --out data/flow_val.npz
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

VAL_SEED = 20261206
VAL_COUNT = 256
BUILD_CHUNK = 64
PASSES = ("clean", "final")


@dataclass(frozen=True)
class SceneConfig:
    size: int = 64
    pad: int = 32  # texture margin around the image, in pixels
    min_objects: int = 2
    max_objects: int = 6
    obj_radius_min: float = 5.0
    obj_radius_max: float = 16.0
    obj_center_margin: float = 6.0
    bg_translation: float = 4.0
    bg_rotation_deg: float = 4.0
    bg_scale: float = 0.04
    bg_nonrigid: float = 1.5
    obj_translation: float = 10.0
    obj_rotation_deg: float = 15.0
    obj_scale: float = 0.10
    obj_nonrigid: float = 0.75
    nonrigid_components: int = 3
    flat_object_prob: float = 0.2
    inverse_iters: int = 8


DEFAULT_CONFIG = SceneConfig()


def _rand(gen: torch.Generator, shape, lo: float, hi: float) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(shape, generator=gen, device=gen.device)


# --------------------------------------------------------------------------
# scene sampling
# --------------------------------------------------------------------------


def make_textures(n: int, layers: int, tex_size: int, gen: torch.Generator, flat: torch.Tensor) -> torch.Tensor:
    """Random multi-scale colour textures, one per layer: [n, L, 3, T, T] in 0..255."""
    dev = gen.device
    b = n * layers
    acc = torch.zeros(b, 3, tex_size, tex_size, device=dev)
    beta = _rand(gen, (b, 1, 1, 1), 0.4, 1.6)  # spectral slope of the noise
    chroma_w = _rand(gen, (b, 1, 1, 1), 0.0, 0.8)
    g = 4
    while g <= tex_size:
        lum = torch.randn((b, 1, g, g), generator=gen, device=dev)
        chroma = torch.randn((b, 3, g, g), generator=gen, device=dev)
        octave = lum + chroma_w * chroma
        if g != tex_size:
            octave = F.interpolate(octave, size=(tex_size, tex_size), mode="bicubic", align_corners=False)
        acc = acc + torch.pow(torch.full_like(beta, g / 4.0), -beta) * octave
        g *= 2
    acc = acc / acc.flatten(1).std(dim=1).clamp_min(1e-6)[:, None, None, None]

    coords = torch.arange(tex_size, device=dev, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    for _ in range(2):  # oriented gratings (stripes) on about half of the layers
        on = (torch.rand((b, 1, 1, 1), generator=gen, device=dev) < 0.5).float()
        freq = _rand(gen, (b, 1, 1, 1), 0.03, 0.30)
        theta = _rand(gen, (b, 1, 1, 1), 0.0, math.pi)
        phase = _rand(gen, (b, 1, 1, 1), 0.0, 2.0 * math.pi)
        amp = _rand(gen, (b, 1, 1, 1), 0.3, 1.5) * on
        color = _rand(gen, (b, 3, 1, 1), -1.0, 1.0)
        wave = torch.sin(2.0 * math.pi * freq * (torch.cos(theta) * xx + torch.sin(theta) * yy) + phase)
        acc = acc + amp * color * wave

    base = _rand(gen, (b, 3, 1, 1), 40.0, 215.0)
    contrast = _rand(gen, (b, 1, 1, 1), 18.0, 60.0)
    contrast = torch.where(flat.reshape(b, 1, 1, 1), 0.12 * contrast, contrast)
    tex = (base + contrast * acc).clamp(0.0, 255.0)
    return tex.view(n, layers, 3, tex_size, tex_size)


def sample_scenes(n: int, gen: torch.Generator, cfg: SceneConfig = DEFAULT_CONFIG) -> dict[str, torch.Tensor]:
    dev = gen.device
    size = cfg.size
    layers = cfg.max_objects + 1  # layer 0 is the background, higher index = closer
    comps = cfg.nonrigid_components
    mid = (size - 1) / 2.0

    n_obj = torch.randint(cfg.min_objects, cfg.max_objects + 1, (n,), generator=gen, device=dev)
    layer_ids = torch.arange(layers, device=dev)
    active = layer_ids[None, :] <= n_obj[:, None]

    center = torch.empty(n, layers, 2, device=dev)
    center[:, 0] = mid
    center[:, 1:] = _rand(gen, (n, layers - 1, 2), -cfg.obj_center_margin, size - 1 + cfg.obj_center_margin)

    deg = math.pi / 180.0
    rot = torch.cat(
        [
            _rand(gen, (n, 1), -cfg.bg_rotation_deg * deg, cfg.bg_rotation_deg * deg),
            _rand(gen, (n, layers - 1), -cfg.obj_rotation_deg * deg, cfg.obj_rotation_deg * deg),
        ],
        dim=1,
    )
    scale = torch.cat(
        [
            _rand(gen, (n, 1), -cfg.bg_scale, cfg.bg_scale),
            _rand(gen, (n, layers - 1), -cfg.obj_scale, cfg.obj_scale),
        ],
        dim=1,
    )
    bg_t = _rand(gen, (n, 1, 2), -cfg.bg_translation, cfg.bg_translation)
    rel_t = _rand(gen, (n, layers - 1, 2), -cfg.obj_translation, cfg.obj_translation)
    trans = torch.cat([bg_t, bg_t + rel_t], dim=1)
    s = 1.0 + scale
    cos, sin = torch.cos(rot), torch.sin(rot)
    affine = torch.stack(
        [torch.stack([s * cos, -s * sin], dim=-1), torch.stack([s * sin, s * cos], dim=-1)],
        dim=-2,
    )  # [n, L, 2, 2]

    amp_max = torch.full((n, layers), cfg.obj_nonrigid, device=dev)
    amp_max[:, 0] = cfg.bg_nonrigid
    amp = amp_max * torch.rand((n, layers), generator=gen, device=dev)
    fmag = _rand(gen, (n, layers, 2, comps), 0.5 / size, 2.5 / size)
    fang = _rand(gen, (n, layers, 2, comps), 0.0, 2.0 * math.pi)
    nr_freq = 2.0 * math.pi * torch.stack([fmag * torch.cos(fang), fmag * torch.sin(fang)], dim=-1)
    nr_phase = _rand(gen, (n, layers, 2, comps), 0.0, 2.0 * math.pi)
    w = torch.rand((n, layers, 2, comps), generator=gen, device=dev) + 1e-3
    nr_amp = amp[:, :, None, None] * w / w.sum(dim=-1, keepdim=True)

    radius = _rand(gen, (n, layers), cfg.obj_radius_min, cfg.obj_radius_max)
    aspect = _rand(gen, (n, layers), 0.55, 1.0)
    orient = _rand(gen, (n, layers), 0.0, math.pi)
    sexp = _rand(gen, (n, layers), 1.6, 4.0)
    harm_scale = torch.tensor([0.18, 0.12, 0.07], device=dev)
    harm_amp = _rand(gen, (n, layers, 3), -1.0, 1.0) * harm_scale
    harm_phase = _rand(gen, (n, layers, 3), 0.0, 2.0 * math.pi)

    flat = torch.rand((n, layers), generator=gen, device=dev) < cfg.flat_object_prob
    flat[:, 0] = False
    tex = make_textures(n, layers, size + 2 * cfg.pad, gen, flat)

    return {
        "active": active,
        "center": center,
        "affine": affine,
        "trans": trans,
        "nr_freq": nr_freq,
        "nr_phase": nr_phase,
        "nr_amp": nr_amp,
        "radius": radius,
        "aspect": aspect,
        "orient": orient,
        "sexp": sexp,
        "harm_amp": harm_amp,
        "harm_phase": harm_phase,
        "tex": tex,
    }


# --------------------------------------------------------------------------
# layer geometry
# --------------------------------------------------------------------------


def _nonrigid(scene: dict, x: torch.Tensor) -> torch.Tensor:
    """Smooth per-layer deformation evaluated at points x [n, L, H, W, 2]."""
    freq = scene["nr_freq"][:, :, None, None]  # [n, L, 1, 1, 2(axis), J, 2(xy)]
    phase = scene["nr_phase"][:, :, None, None]  # [n, L, 1, 1, 2, J]
    amp = scene["nr_amp"][:, :, None, None]
    px = x[..., 0][..., None, None]
    py = x[..., 1][..., None, None]
    arg = freq[..., 0] * px + freq[..., 1] * py + phase
    return (amp * torch.sin(arg)).sum(dim=-1)


def _affine_parts(scene: dict):
    a = scene["affine"]
    return tuple(a[..., i, j][:, :, None, None] for i in range(2) for j in range(2))


def apply_motion(scene: dict, x: torch.Tensor) -> torch.Tensor:
    """Frame-1 points x [n, L, H, W, 2] of every layer -> their frame-2 positions."""
    c = scene["center"][:, :, None, None, :]
    t = scene["trans"][:, :, None, None, :]
    a00, a01, a10, a11 = _affine_parts(scene)
    d = x - c
    moved = torch.stack([a00 * d[..., 0] + a01 * d[..., 1], a10 * d[..., 0] + a11 * d[..., 1]], dim=-1)
    return moved + c + t + _nonrigid(scene, x)


def inverse_motion(scene: dict, q: torch.Tensor, iters: int) -> torch.Tensor:
    """Frame-2 points q [n, L, H, W, 2] -> frame-1 points of every layer (fixed point)."""
    c = scene["center"][:, :, None, None, :]
    t = scene["trans"][:, :, None, None, :]
    a00, a01, a10, a11 = _affine_parts(scene)
    det = a00 * a11 - a01 * a10
    i00, i01, i10, i11 = a11 / det, -a01 / det, -a10 / det, a00 / det
    base = q - c - t

    def solve(rhs: torch.Tensor) -> torch.Tensor:
        return c + torch.stack([i00 * rhs[..., 0] + i01 * rhs[..., 1], i10 * rhs[..., 0] + i11 * rhs[..., 1]], dim=-1)

    x = solve(base)
    for _ in range(iters):
        x = solve(base - _nonrigid(scene, x))
    return x


def inside(scene: dict, x: torch.Tensor) -> torch.Tensor:
    """Layer coverage of frame-1 points x [n, L, H, W, 2] -> bool [n, L, H, W]."""
    d = x - scene["center"][:, :, None, None, :]
    orient = scene["orient"][:, :, None, None]
    co, si = torch.cos(orient), torch.sin(orient)
    u = co * d[..., 0] + si * d[..., 1]
    v = (-si * d[..., 0] + co * d[..., 1]) / scene["aspect"][:, :, None, None]
    e = scene["sexp"][:, :, None, None]
    rho = (u.abs().pow(e) + v.abs().pow(e)).pow(1.0 / e)
    phi = torch.atan2(v, u)
    harm_amp = scene["harm_amp"]
    harm_phase = scene["harm_phase"]
    shape = torch.ones_like(phi)
    for h in range(harm_amp.shape[-1]):
        shape = shape + harm_amp[:, :, None, None, h] * torch.cos((h + 1) * phi + harm_phase[:, :, None, None, h])
    covered = rho <= scene["radius"][:, :, None, None] * shape
    covered[:, 0] = True
    return covered & scene["active"][:, :, None, None]


def _sample_texture(tex: torch.Tensor, x: torch.Tensor, pad: int) -> torch.Tensor:
    n, layers, ch, tsize, _ = tex.shape
    h, w = x.shape[2], x.shape[3]
    grid = 2.0 * (x + pad) / (tsize - 1) - 1.0
    out = F.grid_sample(
        tex.reshape(n * layers, ch, tsize, tsize),
        grid.reshape(n * layers, h, w, 2),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return out.view(n, layers, ch, h, w)


def _topmost(covered: torch.Tensor) -> torch.Tensor:
    layers = covered.shape[1]
    ids = torch.arange(1, layers + 1, device=covered.device).view(1, layers, 1, 1)
    return (covered.long() * ids).argmax(dim=1)


def render(scene: dict, cfg: SceneConfig = DEFAULT_CONFIG):
    """Render frame 1, frame 2 (float 0..255), flow [n,2,H,W] and unmatched [n,H,W]."""
    n, layers = scene["active"].shape
    size = cfg.size
    dev = scene["center"].device
    coords = torch.arange(size, device=dev, dtype=torch.float32)
    ys, xs = torch.meshgrid(coords, coords, indexing="ij")
    grid = torch.stack([xs, ys], dim=-1)
    pts = grid[None, None].expand(n, layers, size, size, 2)
    layer_ids = torch.arange(layers, device=dev).view(1, layers, 1, 1)

    # frame 1
    vis1 = _topmost(inside(scene, pts))
    flow_all = apply_motion(scene, pts) - pts
    flow = torch.gather(flow_all, 1, vis1[:, None, :, :, None].expand(n, 1, size, size, 2)).squeeze(1)
    tex1 = _sample_texture(scene["tex"], pts, cfg.pad)
    img1 = torch.gather(tex1, 1, vis1[:, None, None].expand(n, 1, 3, size, size)).squeeze(1)

    # frame 2
    src2 = inverse_motion(scene, pts, cfg.inverse_iters)
    vis2 = _topmost(inside(scene, src2))
    tex2 = _sample_texture(scene["tex"], src2, cfg.pad)
    img2 = torch.gather(tex2, 1, vis2[:, None, None].expand(n, 1, 3, size, size)).squeeze(1)

    # frame-1 pixels whose layer is hidden (or out of view) at their frame-2 position
    target = grid[None] + flow  # [n, H, W, 2]
    src_t = inverse_motion(scene, target[:, None].expand(n, layers, size, size, 2), cfg.inverse_iters)
    above = layer_ids > vis1[:, None]
    occluded = (inside(scene, src_t) & above).any(dim=1)
    out_of_view = (
        (target[..., 0] < 0) | (target[..., 0] > size - 1) | (target[..., 1] < 0) | (target[..., 1] > size - 1)
    )
    unmatched = occluded | out_of_view
    return img1, img2, flow.permute(0, 3, 1, 2).contiguous(), unmatched


# --------------------------------------------------------------------------
# photometric degradation ("final" pass)
# --------------------------------------------------------------------------


def _gaussian_blur(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    n, ch, h, w = x.shape
    r = 3
    taps = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    s = sigma.clamp_min(1e-3)[:, None]
    k = torch.exp(-0.5 * (taps[None] / s) ** 2)
    k = (k / k.sum(dim=1, keepdim=True)).repeat_interleave(ch, dim=0)  # [n*ch, 7]
    xp = F.pad(x.reshape(1, n * ch, h, w), (r, r, r, r), mode="replicate")
    y = F.conv2d(xp, k.view(n * ch, 1, 1, 2 * r + 1), groups=n * ch)
    y = F.conv2d(y, k.view(n * ch, 1, 2 * r + 1, 1), groups=n * ch)
    return y.view(n, ch, h, w)


def degrade(img: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Independent per-frame photometric changes; img float [n,3,H,W] in 0..255."""
    n, _, h, w = img.shape
    dev = img.device
    x = img / 255.0
    gain = _rand(gen, (n, 3, 1, 1), 0.8, 1.2) * _rand(gen, (n, 1, 1, 1), 0.8, 1.2)
    bias = _rand(gen, (n, 3, 1, 1), -0.06, 0.06)
    illum_amp = _rand(gen, (n, 1, 1, 1), 0.0, 0.3)
    illum = F.interpolate(torch.randn((n, 1, 3, 3), generator=gen, device=dev), size=(h, w), mode="bicubic", align_corners=False)
    x = (x * gain * (1.0 + 0.5 * illum_amp * illum.clamp(-2.0, 2.0)) + bias).clamp(0.0, 1.0)
    gamma = torch.exp(_rand(gen, (n, 1, 1, 1), math.log(0.75), math.log(1.35)))
    x = x.clamp_min(1e-6).pow(gamma)
    x = _gaussian_blur(x, _rand(gen, (n,), 0.0, 1.2))
    fog_alpha = _rand(gen, (n, 1, 1, 1), 0.0, 0.35)
    fog_field = F.interpolate(torch.rand((n, 1, 3, 3), generator=gen, device=dev), size=(h, w), mode="bilinear", align_corners=True)
    alpha = fog_alpha * (0.5 + 0.5 * fog_field)
    fog_color = _rand(gen, (n, 1, 1, 1), 0.55, 0.9)
    x = x * (1.0 - alpha) + fog_color * alpha
    noise = _rand(gen, (n, 1, 1, 1), 0.004, 0.025)
    x = x + noise * torch.randn(x.shape, generator=gen, device=dev)
    return x.clamp(0.0, 1.0) * 255.0


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------


@torch.no_grad()
def generate_scenes(n: int, gen: torch.Generator, cfg: SceneConfig = DEFAULT_CONFIG) -> dict:
    """Both passes of n scenes. Images are float tensors holding integers 0..255."""
    scene = sample_scenes(n, gen, cfg)
    img1, img2, flow, unmatched = render(scene, cfg)
    return {
        "flow": flow,
        "unmatched": unmatched,
        "clean": (img1.round(), img2.round()),
        "final": (degrade(img1, gen).round(), degrade(img2, gen).round()),
    }


@torch.no_grad()
def training_batch(n: int, gen: torch.Generator, cfg: SceneConfig = DEFAULT_CONFIG, final_prob: float = 0.5):
    """One on-the-fly training batch: image1, image2 (float 0..255), flow [n,2,H,W].

    Each sample is rendered in the clean pass or, with probability final_prob,
    in the final pass.
    """
    scene = sample_scenes(n, gen, cfg)
    img1, img2, flow, _ = render(scene, cfg)
    use_final = torch.rand((n, 1, 1, 1), generator=gen, device=gen.device) < final_prob
    deg1 = degrade(img1, gen)
    deg2 = degrade(img2, gen)
    img1 = torch.where(use_final, deg1, img1).round()
    img2 = torch.where(use_final, deg2, img2).round()
    return img1, img2, flow


def build_split(count: int, seed: int, cfg: SceneConfig = DEFAULT_CONFIG, device: str = "cpu") -> dict[str, np.ndarray]:
    """A fixed evaluation set: uint8 images for both passes, float32 flow, bool unmatched."""
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    parts: dict[str, list[np.ndarray]] = {}
    done = 0
    while done < count:
        m = min(BUILD_CHUNK, count - done)
        out = generate_scenes(m, gen, cfg)
        chunk = {
            "image1_clean": out["clean"][0],
            "image2_clean": out["clean"][1],
            "image1_final": out["final"][0],
            "image2_final": out["final"][1],
        }
        for key, value in chunk.items():
            parts.setdefault(key, []).append(value.to(torch.uint8).cpu().numpy())
        parts.setdefault("flow", []).append(out["flow"].float().cpu().numpy())
        parts.setdefault("unmatched", []).append(out["unmatched"].cpu().numpy())
        done += m
    return {key: np.concatenate(value, axis=0) for key, value in parts.items()}


IMAGE_KEYS = ("image1_clean", "image2_clean", "image1_final", "image2_final")


def save_images(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{key: arrays[key] for key in IMAGE_KEYS})


def save_labels(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, flow=arrays["flow"].astype(np.float16), unmatched=arrays["unmatched"].astype(np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["val"], default="val")
    parser.add_argument("--out", default="data/flow_val.npz")
    parser.add_argument("--count", type=int, default=VAL_COUNT)
    parser.add_argument("--seed", type=int, default=VAL_SEED)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"{out} exists; skipping (use --force to rebuild)")
        return
    arrays = build_split(args.count, args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        **{key: arrays[key] for key in IMAGE_KEYS},
        flow=arrays["flow"].astype(np.float16),
        unmatched=arrays["unmatched"].astype(np.uint8),
    )
    info = {
        "split": args.split,
        "count": args.count,
        "seed": args.seed,
        "chunk": BUILD_CHUNK,
        "config": asdict(DEFAULT_CONFIG),
        "max_abs_flow": float(np.abs(arrays["flow"]).max()),
        "mean_flow_magnitude": float(np.linalg.norm(arrays["flow"], axis=1).mean()),
        "unmatched_fraction": float(arrays["unmatched"].mean()),
    }
    out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
