"""Review probe (simpler alternative): a plain U-Net that regresses flow from the two stacked frames
in one pass. No feature warping, no recurrence, no cost volume. Everything else is the reference's
trainer (method/train_mini_waft.py): the same data stream (data seed 1000 + seed), budget (20k steps
x 32 = 640k pairs), AdamW + OneCycle 4e-4, clipping, outputs and metadata. Loss: per-pixel L1 on the
flow (a unit-scale Laplace NLL, close to the reference's Laplace mixture).

    python method/vprobe_unet.py --seed 2 --output-dir DIR --method-name probe_unet
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_mini_waft as T  # noqa: E402


def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
    )


class UNetFlow(nn.Module):
    def __init__(self, dims=(48, 96, 160, 256)):
        super().__init__()
        d1, d2, d3, d4 = dims
        self.e1, self.e2, self.e3, self.e4 = block(6, d1), block(d1, d2), block(d2, d3), block(d3, d4)
        self.d3, self.d2, self.d1 = block(d4 + d3, d3), block(d3 + d2, d2), block(d2 + d1, d1)
        self.head = nn.Conv2d(d1, 2, 1)

    def forward(self, image1, image2, iters=None, flow_gt=None):
        x = torch.cat([image1, image2], dim=1) / 127.5 - 1.0
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        e4 = self.e4(F.avg_pool2d(e3, 2))
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([up(e4, e3), e3], dim=1))
        d2 = self.d2(torch.cat([up(d3, e2), e2], dim=1))
        d1 = self.d1(torch.cat([up(d2, e1), e1], dim=1))
        flow = self.head(d1)
        out = {"flow": [flow]}
        if flow_gt is not None:
            out["nf"] = [(flow - flow_gt).abs()]
        return out


T.build_model = lambda args: UNetFlow()

if __name__ == "__main__":
    T.main()
    out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
    meta = json.loads((out / "metadata.json").read_text())
    meta.update({"algorithm": "review probe: plain U-Net flow regressor (no warping, no recurrence)",
                 "use_warp": False, "model": {"unet_dims": [48, 96, 160, 256]}})
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
