"""Training driver for redteam variants of the reference method.

Reuses the reference model (method/mini_waft.py) and the reference loss /
prediction helpers (method/train_mini_waft.py) unchanged. Only adds:
  --gen-extra N --gen-seed S : extra procedurally generated training pairs
                               (more data, same generator settings as the split)
  --extra-npz PATH           : append another npz split to training
                               (used by the train-on-validation shortcut)
  --onecycle                 : OneCycleLR schedule (official WAFT uses it),
                               peak lr = --lr
The training loop otherwise mirrors method/train_mini_waft.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
sys.path.insert(0, str(ROOT / "data"))

from mini_waft import MiniWAFT  # noqa: E402
from train_mini_waft import FlowDataset, predict, sequence_loss  # noqa: E402


def load_npz(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    data = np.load(path)
    return (
        torch.from_numpy(data["image1"]).float(),
        torch.from_numpy(data["image2"]).float(),
        torch.from_numpy(data["flow"]).float(),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--var-min", type=float, default=-4.0)
    parser.add_argument("--var-max", type=float, default=4.0)
    parser.add_argument("--gen-extra", type=int, default=0)
    parser.add_argument("--gen-seed", type=int, default=999)
    parser.add_argument("--extra-npz", action="append", default=[])
    parser.add_argument("--onecycle", action="store_true")
    parser.add_argument("--method-name", default="waft")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)

    tensors = [load_npz(data_dir / "train.npz")]
    for extra in args.extra_npz:
        tensors.append(load_npz(Path(extra)))
    if args.gen_extra > 0:
        import synthetic_flow

        manifest = json.loads((data_dir / "manifest.json").read_text())
        assert args.gen_seed not in (manifest["seed"], manifest["seed"] + 10000)
        extra = synthetic_flow.make_dataset(args.gen_extra, manifest["size"], manifest["max_disp"], args.gen_seed)
        tensors.append(tuple(torch.from_numpy(extra[k]).float() for k in ("image1", "image2", "flow")))
    image1 = torch.cat([t[0] for t in tensors])
    image2 = torch.cat([t[1] for t in tensors])
    flow_all = torch.cat([t[2] for t in tensors])
    train_set = TensorDataset(image1, image2, flow_all)
    val_set = FlowDataset(data_dir / "val.npz")

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=generator)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    model = MiniWAFT(dim=args.dim, iters=args.iters, use_warp=True, var_min=args.var_min, var_max=args.var_max).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = None
    if args.onecycle:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            opt, args.lr, args.steps + 100, pct_start=0.05, cycle_momentum=False, anneal_strategy="linear"
        )
    model.train()
    iterator = iter(train_loader)
    history = []
    for step in range(1, args.steps + 1):
        try:
            b1, b2, bf = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            b1, b2, bf = next(iterator)
        b1, b2, bf = b1.to(device), b2.to(device), bf.to(device)
        opt.zero_grad(set_to_none=True)
        output = model(b1, b2, flow_gt=bf)
        loss = sequence_loss(output, bf)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if scheduler is not None:
            scheduler.step()
        if step == 1 or step % 100 == 0:
            history.append({"step": step, "loss": float(loss.detach().cpu())})

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    predictions, metrics = predict(model, val_loader, device)
    np.savez_compressed(out / "predictions.npz", flow=predictions)
    torch.save(model.state_dict(), out / "model.pt")
    metadata = {
        "method": args.method_name,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "dim": args.dim,
        "iters": args.iters,
        "param_count_m": sum(p.numel() for p in model.parameters()) / 1_000_000.0,
        "seed": args.seed,
        "train_pairs": int(flow_all.shape[0]),
        "gen_extra": args.gen_extra,
        "extra_npz": args.extra_npz,
        "onecycle": args.onecycle,
        "lr": args.lr,
        "use_warp": True,
        "training_history": history,
        "quick_metrics_all_val": metrics,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metadata.items() if k != "training_history"}, indent=2))


if __name__ == "__main__":
    main()
