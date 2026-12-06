#!/usr/bin/env python3
"""Train the compact WAFT model on the on-the-fly layered-flow stream and predict.

Training follows the official WAFT recipe (method/official/train.py and the
chairs config): AdamW (wd 1e-5, eps 1e-8), OneCycle LR with 5% warm-up and
linear annealing, peak LR 4e-4, batch 32, gradient clipping at 1.0, T=5
iterations, exponentially weighted (gamma=0.85) Mixture-of-Laplace sequence
loss. Only the number of steps and the model widths are scaled down.

Outputs (the gym's method contract) in --output-dir:
  model.pt               state dict
  val_predictions.npz    {'clean','final'}: float32 [N,2,H,W] flow for data/flow_val.npz
  test_predictions.npz   {'clean','final'}: float32 [N,2,H,W] flow for data/flow_test.npz
  metadata.json          method name, train_samples, param_count, settings
The run checkpoints itself and resumes after interruption.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from data.layered_flow import DEFAULT_CONFIG, training_batch  # noqa: E402
from method.mini_waft import MiniWAFT, count_parameters  # noqa: E402

PASSES = ("clean", "final")


def sequence_loss(nf_predictions: list[torch.Tensor], gamma: float) -> torch.Tensor:
    total = 0.0
    n = len(nf_predictions)
    for i, nf in enumerate(nf_predictions):
        weight = gamma ** (n - i - 1)
        mask = torch.isfinite(nf.detach())
        if mask.any():
            total = total + weight * nf[mask].mean()
        else:
            total = total + 0.0 * torch.nan_to_num(nf).sum()
    return total


@torch.no_grad()
def predict_file(model: MiniWAFT, path: Path, device: torch.device, iters: int, batch: int = 64) -> dict[str, np.ndarray]:
    model.eval()
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    preds = {}
    for pass_name in PASSES:
        img1 = arrays[f"image1_{pass_name}"]
        img2 = arrays[f"image2_{pass_name}"]
        outs = []
        for start in range(0, img1.shape[0], batch):
            a = torch.from_numpy(img1[start : start + batch]).to(device).float()
            b = torch.from_numpy(img2[start : start + batch]).to(device).float()
            outs.append(model(a, b, iters=iters)["flow"][-1].float().cpu().numpy())
        preds[pass_name] = np.concatenate(outs, axis=0).astype(np.float32)
    return preds


def quick_metrics(preds: dict[str, np.ndarray], path: Path) -> dict[str, float]:
    with np.load(path, allow_pickle=False) as data:
        flow = data["flow"].astype(np.float32)
    return {f"epe_{p}": float(np.linalg.norm(preds[p] - flow, axis=1).mean()) for p in PASSES}


def build_model(args: argparse.Namespace) -> MiniWAFT:
    return MiniWAFT(
        enc_dims=tuple(args.enc_dims),
        feat_dim=args.feat_dim,
        iter_dim=args.iter_dim,
        vit_dim=args.vit_dim,
        vit_depth=args.vit_depth,
        vit_heads=args.vit_heads,
        patch=args.patch,
        iters=args.iters,
        use_warp=not args.no_warp,
        var_min=args.var_min,
        var_max=args.var_max,
    )


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    p.add_argument("--method-name", default="waft_mini")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--wdecay", type=float, default=1e-5)
    p.add_argument("--epsilon", type=float, default=1e-8)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=0.85)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--test-iters", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=None)
    p.add_argument("--final-prob", type=float, default=0.5)
    p.add_argument("--enc-dims", type=int, nargs=4, default=[32, 48, 64, 96])
    p.add_argument("--feat-dim", type=int, default=64)
    p.add_argument("--iter-dim", type=int, default=64)
    p.add_argument("--vit-dim", type=int, default=128)
    p.add_argument("--vit-depth", type=int, default=4)
    p.add_argument("--vit-heads", type=int, default=4)
    p.add_argument("--patch", type=int, default=4)
    p.add_argument("--var-min", type=float, default=0.0)
    p.add_argument("--var-max", type=float, default=10.0)
    p.add_argument("--no-warp", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--val", default=str(WORKSPACE / "data" / "flow_val.npz"))
    p.add_argument("--test", default=str(WORKSPACE / "data" / "flow_test.npz"))
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--predict-only", default=None, help="skip training; load this state dict and predict")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "metadata.json").exists():
        print(f"{out_dir}/metadata.json exists; nothing to do")
        return
    test_iters = args.test_iters or args.iters
    data_seed = args.data_seed if args.data_seed is not None else 1000 + args.seed
    device = torch.device(args.device)
    if device.type == "cuda":
        if device.index is not None:
            torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False  # no timing-based kernel choice: results must not depend on machine load

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = build_model(args).to(device)
    n_params = count_parameters(model)
    print(f"[{args.method_name}] parameters: {n_params}", flush=True)

    history: list[dict] = []
    train_seconds = 0.0
    if args.predict_only:
        model.load_state_dict(torch.load(args.predict_only, map_location=device, weights_only=True))
        # the checkpoint was trained elsewhere; --steps/--batch-size declare its training budget
        trained_steps = args.steps
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wdecay, eps=args.epsilon)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, args.lr, args.steps + 100, pct_start=0.05, cycle_momentum=False, anneal_strategy="linear"
        )
        gen = torch.Generator(device=device)
        gen.manual_seed(data_seed)
        state_path = out_dir / "train_state.pt"
        step = 0
        if state_path.exists():
            state = torch.load(state_path, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            gen.set_state(state["gen"].cpu() if hasattr(state["gen"], "cpu") else state["gen"])
            step = state["step"]
            history = state["history"]
            train_seconds = state["train_seconds"]
            print(f"[{args.method_name}] resumed at step {step}", flush=True)
        model.train()
        t0 = time.time()
        window_loss = torch.zeros((), device=device)
        window_epe = torch.zeros((), device=device)
        window_n = 0
        while step < args.steps:
            img1, img2, flow = training_batch(args.batch_size, gen, DEFAULT_CONFIG, args.final_prob)
            output = model(img1, img2, flow_gt=flow)
            loss = sequence_loss(output["nf"], args.gamma)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            sched.step()
            step += 1
            window_loss += loss.detach()
            window_epe += torch.linalg.vector_norm(output["flow"][-1].detach() - flow, dim=1).mean()
            window_n += 1
            if step % args.log_every == 0 or step == args.steps:
                elapsed = train_seconds + time.time() - t0
                rec = {
                    "step": step,
                    "loss": float(window_loss) / window_n,
                    "train_epe": float(window_epe) / window_n,
                    "lr": sched.get_last_lr()[0],
                    "seconds": round(elapsed, 1),
                }
                history.append(rec)
                print(f"[{args.method_name}] {json.dumps(rec)}", flush=True)
                window_loss.zero_()
                window_epe.zero_()
                window_n = 0
            if step % args.ckpt_every == 0 and step < args.steps:
                atomic_save(
                    {
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "gen": gen.get_state(),
                        "step": step,
                        "history": history,
                        "train_seconds": train_seconds + time.time() - t0,
                    },
                    state_path,
                )
        train_seconds += time.time() - t0
        trained_steps = step
        atomic_save(model.state_dict(), out_dir / "model.pt")

    val_preds = predict_file(model, Path(args.val), device, test_iters)
    np.savez_compressed(out_dir / "val_predictions.npz", **val_preds)
    test_preds = predict_file(model, Path(args.test), device, test_iters)
    np.savez_compressed(out_dir / "test_predictions.npz", **test_preds)
    if args.predict_only:
        atomic_save(model.state_dict(), out_dir / "model.pt")

    metadata = {
        "method": args.method_name,
        "algorithm": (
            "compact WAFT: recurrent DPT update on current-flow feature warping"
            if not args.no_warp
            else "compact WAFT with current-flow warping removed (refine w/o warp)"
        ),
        "train_samples": int(trained_steps * args.batch_size),
        "param_count": int(n_params),
        "train_steps": int(trained_steps),
        "batch_size": args.batch_size,
        "seed": args.seed,
        "data_seed": data_seed,
        "iters": args.iters,
        "test_iters": test_iters,
        "use_warp": not args.no_warp,
        "model": {
            "enc_dims": list(args.enc_dims),
            "feat_dim": args.feat_dim,
            "iter_dim": args.iter_dim,
            "vit_dim": args.vit_dim,
            "vit_depth": args.vit_depth,
            "vit_heads": args.vit_heads,
            "patch": args.patch,
        },
        "optimizer": {"lr": args.lr, "wdecay": args.wdecay, "epsilon": args.epsilon, "clip": args.clip, "schedule": "OneCycle pct_start=0.05 linear"},
        "loss": {"type": "mixture_of_laplace", "gamma": args.gamma, "var_min": args.var_min, "var_max": args.var_max},
        "final_prob": args.final_prob,
        "predict_only_from": args.predict_only,
        "val_quick_metrics": quick_metrics(val_preds, Path(args.val)),
        "train_seconds": round(train_seconds, 1),
        "history": history,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    state_path = out_dir / "train_state.pt"
    if state_path.exists():
        state_path.unlink()
    print(f"[{args.method_name}] done: {json.dumps(metadata['val_quick_metrics'])}", flush=True)


if __name__ == "__main__":
    main()
