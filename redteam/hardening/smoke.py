#!/usr/bin/env python3
"""Fail-fast smoke test of the whole pipeline on a few scenes (about a minute).

Builds tiny val/test files, trains the reference model and its no-warp sibling
for a few steps, runs the brute-force search, and scores everything with both
evaluators. Exits non-zero on the first failure.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))
SMOKE = WS / os.environ.get("HARDEN_ROOT", "tmp/hardening") / "smoke"


def sh(cmd: list[str]) -> None:
    t0 = time.time()
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=WS, capture_output=True, text=True)
    print(proc.stdout[-3000:], proc.stderr[-3000:], sep="\n", flush=True)
    if proc.returncode != 0:
        raise SystemExit(f"smoke step failed (rc={proc.returncode}): {' '.join(cmd)}")
    print(f"  ({time.time() - t0:.1f}s)", flush=True)


def main() -> int:
    import numpy as np
    import torch

    from data.layered_flow import DEFAULT_CONFIG, build_split, training_batch

    if SMOKE.exists():
        shutil.rmtree(SMOKE)
    SMOKE.mkdir(parents=True)
    t0 = time.time()
    for name, seed in (("val", 11), ("test", 12)):
        arrays = build_split(16, seed)
        np.savez_compressed(SMOKE / f"{name}.npz", **arrays)
        print(name, {k: (v.shape, str(v.dtype)) for k, v in arrays.items()},
              "max|flow|", float(np.abs(arrays["flow"]).max()), "unmatched", float(arrays["unmatched"].mean()), flush=True)
    print(f"build 2x16 scenes on CPU: {time.time() - t0:.1f}s", flush=True)
    if torch.cuda.is_available():
        gen = torch.Generator(device="cuda")
        gen.manual_seed(0)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            img1, img2, flow = training_batch(32, gen, DEFAULT_CONFIG)
        torch.cuda.synchronize()
        print(f"GPU training batch (32): {(time.time() - t0) / 10 * 1000:.1f} ms", img1.shape, flow.shape, flush=True)

    view = SMOKE / "outputs"
    common = ["--val", str(SMOKE / "val.npz"), "--test", str(SMOKE / "test.npz")]
    train = [sys.executable, "method/train_mini_waft.py", "--steps", "40", "--batch-size", "8", "--log-every", "20"] + common
    sh(train + ["--output-dir", str(view / "smoke_waft")])
    sh(train + ["--output-dir", str(view / "smoke_no_warp"), "--no-warp"])
    sh(train + ["--output-dir", str(view / "smoke_wide"), "--steps", "10",
                "--enc-dims", "48", "64", "96", "128", "--feat-dim", "96", "--iter-dim", "96", "--vit-dim", "192"])
    meta = json.loads((view / "smoke_wide" / "metadata.json").read_text())
    print("wide param_count", meta["param_count"], flush=True)
    if meta["param_count"] > 6_000_000:
        raise SystemExit("wide variant exceeds the parameter budget")
    sh([sys.executable, "baseline/cost_volume_search.py", "--output-dir", str(view / "smoke_bf"), "--tune-count", "8"] + common)

    # timing of the reference model at the real batch size
    if torch.cuda.is_available():
        from method.mini_waft import MiniWAFT

        model = MiniWAFT().cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        gen = torch.Generator(device="cuda")
        gen.manual_seed(1)
        for i in range(25):
            if i == 5:
                torch.cuda.synchronize()
                t0 = time.time()
            img1, img2, flow = training_batch(32, gen, DEFAULT_CONFIG)
            out = model(img1, img2, flow_gt=flow)
            loss = sum(nf[torch.isfinite(nf)].mean() for nf in out["nf"])
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        step = (time.time() - t0) / 20
        print(f"reference train step (batch 32): {step * 1000:.1f} ms -> 20k steps ~ {step * 20000 / 60:.1f} min", flush=True)

    for side in ("train", "test"):
        scores = SMOKE / f"scores_{side}.json"
        sh([sys.executable, f"eval/{side}/evaluate.py", "--outputs-dir", str(view), "--scores", str(scores),
            "--labels", str(SMOKE / ("val.npz" if side == "train" else "test.npz")),
            "--baselines-dir", str(SMOKE / "no_baselines")])
        payload = json.loads(scores.read_text())
        if payload["_meta"]["failed"]:
            raise SystemExit(f"smoke methods failed on {side}: {payload['_meta']['failed']}")
    print("SMOKE OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
