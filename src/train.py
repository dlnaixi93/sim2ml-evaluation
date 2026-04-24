"""Train a CNN for low-resolution to high-resolution flow reconstruction."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from model import FlowSuperResolutionCNN


def make_loader(data: np.lib.npyio.NpzFile, split: str, batch_size: int, shuffle: bool) -> DataLoader:
    idx = data[f"{split}_idx"]
    x = torch.from_numpy(data["x_low"][idx]).float()
    y = torch.from_numpy(data["y_high"][idx]).float()
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    data = np.load(args.data)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = FlowSuperResolutionCNN(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    train_loader = make_loader(data, "train", args.batch_size, True)
    val_loader = make_loader(data, "val", args.batch_size, False)
    best_val = float("inf")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch:03d}", leave=False):
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x, output_size=y.shape[-2:])
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                val_loss += loss_fn(model(x, output_size=y.shape[-2:]), y).item() * x.size(0)
        val_loss /= len(val_loader.dataset)
        print(f"epoch={epoch:03d} train_mse={train_loss:.6f} val_mse={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "base_channels": args.base_channels,
                    "mean": torch.from_numpy(data["mean"]),
                    "std": torch.from_numpy(data["std"]),
                    "best_val_mse": best_val,
                },
                args.out,
            )
    print(f"Saved best checkpoint to {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/flow_superres.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/model.pt"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--cpu", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
