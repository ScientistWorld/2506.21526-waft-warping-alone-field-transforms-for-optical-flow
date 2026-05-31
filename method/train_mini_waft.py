from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from mini_waft import MiniWAFT, endpoint_error


class FlowDataset(Dataset):
    def __init__(self, path: Path) -> None:
        data = np.load(path)
        self.image1 = torch.from_numpy(data["image1"]).float()
        self.image2 = torch.from_numpy(data["image2"]).float()
        self.flow = torch.from_numpy(data["flow"]).float()

    def __len__(self) -> int:
        return self.flow.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.image1[index], self.image2[index], self.flow[index]


def sequence_loss(output: dict[str, list[torch.Tensor]], flow: torch.Tensor, gamma: float = 0.85) -> torch.Tensor:
    loss = 0.0
    nf_predictions = output["nf"]
    for i, nf_loss in enumerate(nf_predictions):
        weight = gamma ** (len(nf_predictions) - i - 1)
        finite = (~torch.isnan(nf_loss.detach())) & (~torch.isinf(nf_loss.detach()))
        if finite.any():
            loss = loss + weight * nf_loss[finite].mean()
        else:
            loss = loss + 0.0 * nf_loss.sum()
    return loss


@torch.no_grad()
def predict(model: MiniWAFT, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, dict[str, float]]:
    model.eval()
    preds, epe_values, px1_values, fl_values = [], [], [], []
    for image1, image2, flow in loader:
        image1 = image1.to(device)
        image2 = image2.to(device)
        flow = flow.to(device)
        pred = model(image1, image2)["flow"][-1]
        epe_map = torch.linalg.vector_norm(pred - flow, dim=1)
        mag = torch.linalg.vector_norm(flow, dim=1).clamp_min(1e-6)
        outlier = ((epe_map > 3.0) & ((epe_map / mag) > 0.05)).float()
        preds.append(pred.cpu().numpy())
        epe_values.append(epe_map.mean().item())
        px1_values.append((epe_map < 1.0).float().mean().item())
        fl_values.append(100.0 * outlier.mean().item())
    metrics = {
        "epe": float(np.mean(epe_values)),
        "px1_accuracy": float(np.mean(px1_values)),
        "fl_all": float(np.mean(fl_values)),
    }
    return np.concatenate(preds, axis=0), metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/synthetic_flow")
    parser.add_argument("--output-dir", default="outputs/waft")
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--var-min", type=float, default=-4.0)
    parser.add_argument("--var-max", type=float, default=4.0)
    parser.add_argument("--no-warp", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = FlowDataset(Path(args.data_dir) / "train.npz")
    val_set = FlowDataset(Path(args.data_dir) / "val.npz")
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=generator)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    model = MiniWAFT(
        dim=args.dim,
        iters=args.iters,
        use_warp=not args.no_warp,
        var_min=args.var_min,
        var_max=args.var_max,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    model.train()
    iterator = iter(train_loader)
    history = []
    for step in range(1, args.steps + 1):
        try:
            image1, image2, flow = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            image1, image2, flow = next(iterator)
        image1 = image1.to(device)
        image2 = image2.to(device)
        flow = flow.to(device)
        opt.zero_grad(set_to_none=True)
        output = model(image1, image2, flow_gt=flow)
        loss = sequence_loss(output, flow)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 50 == 0:
            history.append({"step": step, "loss": float(loss.detach().cpu())})

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions, metrics = predict(model, val_loader, device)
    np.savez_compressed(output_dir / "predictions.npz", flow=predictions)
    torch.save(model.state_dict(), output_dir / "model.pt")
    metadata = {
        "method": "waft" if not args.no_warp else "component_removed",
        "algorithm": "MiniWAFT recurrent feature-space warping" if not args.no_warp else "same recurrent model with current-flow warping removed",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "dim": args.dim,
        "iters": args.iters,
        "param_count_m": sum(p.numel() for p in model.parameters()) / 1_000_000.0,
        "seed": args.seed,
        "loss": "mixture_of_laplace",
        "var_min": args.var_min,
        "var_max": args.var_max,
        "use_warp": not args.no_warp,
        "training_history": history,
        "quick_metrics": metrics,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
