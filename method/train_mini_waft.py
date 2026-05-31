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


def sequence_loss(predictions: list[torch.Tensor], flow: torch.Tensor, gamma: float = 0.85) -> torch.Tensor:
    loss = 0.0
    for i, pred in enumerate(predictions):
        weight = gamma ** (len(predictions) - i - 1)
        loss = loss + weight * endpoint_error(pred, flow)
    return loss


@torch.no_grad()
def predict(model: MiniWAFT, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, dict[str, float]]:
    model.eval()
    preds, epe_values, px1_values, fl_values = [], [], [], []
    for image1, image2, flow in loader:
        image1 = image1.to(device)
        image2 = image2.to(device)
        flow = flow.to(device)
        pred = model(image1, image2)[-1]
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

    model = MiniWAFT(dim=args.dim, iters=args.iters, use_warp=not args.no_warp).to(device)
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
        preds = model(image1, image2)
        loss = sequence_loss(preds, flow)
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
        "method": "waft" if not args.no_warp else "no_warp_ablation",
        "algorithm": "MiniWAFT recurrent feature-space warping" if not args.no_warp else "same recurrent model with current-flow warping removed",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "dim": args.dim,
        "iters": args.iters,
        "seed": args.seed,
        "use_warp": not args.no_warp,
        "training_history": history,
        "quick_metrics": metrics,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
