"""Evaluate ML and physics-informed metrics for flow reconstruction."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity

from model import FlowSuperResolutionCNN


def denormalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return x * std + mean


def add_corruption(x: torch.Tensor, noise: float, missing: float, boundary: float, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=x.device).manual_seed(seed)
    corrupted = x + noise * torch.randn(x.shape, generator=generator, device=x.device)
    if missing > 0:
        keep = torch.rand(x.shape, generator=generator, device=x.device) > missing
        corrupted = corrupted * keep
    if boundary > 0:
        perturb = boundary * torch.randn(x[:, :2].shape, generator=generator, device=x.device)
        corrupted[:, :2, 0, :] += perturb[:, :, 0, :]
        corrupted[:, :2, -1, :] += perturb[:, :, -1, :]
        corrupted[:, :2, :, 0] += perturb[:, :, :, 0]
        corrupted[:, :2, :, -1] += perturb[:, :, :, -1]
    return corrupted


def divergence(uv: np.ndarray) -> np.ndarray:
    u = uv[:, 0]
    v = uv[:, 1]
    du_dx = np.gradient(u, axis=2)
    dv_dy = np.gradient(v, axis=1)
    return du_dx + dv_dy


def boundary_violation(pred_uv: np.ndarray, target_uv: np.ndarray) -> float:
    u = pred_uv[:, 0] - target_uv[:, 0]
    v = pred_uv[:, 1] - target_uv[:, 1]
    walls = np.concatenate(
        [
            np.abs(u[:, 0, :]).ravel(),
            np.abs(u[:, :, 0]).ravel(),
            np.abs(u[:, :, -1]).ravel(),
            np.abs(v[:, 0, :]).ravel(),
            np.abs(v[:, -1, :]).ravel(),
            np.abs(v[:, :, 0]).ravel(),
            np.abs(v[:, :, -1]).ravel(),
        ]
    )
    return float(walls.mean())


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = np.mean((pred - target) ** 2)
    peak = float(target.max() - target.min())
    return float(20 * np.log10((peak + 1e-8) / np.sqrt(mse + 1e-12)))


def ssim_velocity(pred: np.ndarray, target: np.ndarray) -> float:
    scores = []
    for i in range(pred.shape[0]):
        for channel in [0, 1]:
            data_range = float(target[i, channel].max() - target[i, channel].min() + 1e-8)
            scores.append(structural_similarity(target[i, channel], pred[i, channel], data_range=data_range))
    return float(np.mean(scores))


def compute_metrics(pred: np.ndarray, target: np.ndarray, noise: float, missing: float, boundary: float) -> dict[str, float]:
    err = pred - target
    return {
        "noise_std": noise,
        "missing_fraction": missing,
        "boundary_perturbation": boundary,
        "l2_error": float(np.linalg.norm(err) / (np.linalg.norm(target) + 1e-8)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "psnr": psnr(pred[:, :2], target[:, :2]),
        "ssim": ssim_velocity(pred, target),
        "divergence_error": float(np.mean(np.abs(divergence(pred[:, :2])))),
        "boundary_violation": boundary_violation(pred[:, :2], target[:, :2]),
    }


def evaluate(args: argparse.Namespace) -> None:
    data = np.load(args.data)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = FlowSuperResolutionCNN(base_channels=int(checkpoint["base_channels"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    idx = data["test_idx"]
    x = torch.from_numpy(data["x_low"][idx]).float()
    target_norm = data["y_high"][idx]
    mean = data["mean"]
    std = data["std"]
    rows = []

    with torch.no_grad():
        for noise in args.noise_levels:
            for missing in args.missing_levels:
                for boundary in args.boundary_levels:
                    x_corr = add_corruption(x, noise, missing, boundary, seed=101)
                    pred_norm = model(x_corr, output_size=target_norm.shape[-2:]).numpy()
                    pred = denormalize(pred_norm, mean, std)
                    target = denormalize(target_norm, mean, std)
                    rows.append(compute_metrics(pred, target, noise, missing, boundary))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    np.savez_compressed(args.predictions, pred=pred, target=target, x_low=x_corr.numpy(), params=data["params"][idx])
    print(f"Saved metrics to {args.out}")
    print(f"Saved sample predictions to {args.predictions}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/flow_superres.npz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("results/model.pt"))
    parser.add_argument("--out", type=Path, default=Path("results/metrics.csv"))
    parser.add_argument("--predictions", type=Path, default=Path("results/predictions.npz"))
    parser.add_argument("--noise-levels", type=float, nargs="+", default=[0.0, 0.03, 0.06, 0.1])
    parser.add_argument("--missing-levels", type=float, nargs="+", default=[0.0, 0.05])
    parser.add_argument("--boundary-levels", type=float, nargs="+", default=[0.0, 0.05])
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
