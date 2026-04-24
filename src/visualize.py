"""Create figures for flow predictions, errors, and sim-to-real gap metrics."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplcache").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def speed(field: np.ndarray) -> np.ndarray:
    return np.sqrt(field[0] ** 2 + field[1] ** 2)


def plot_prediction_triptych(pred: np.ndarray, target: np.ndarray, out: Path, sample: int) -> None:
    vmax = np.percentile(speed(target[sample]), 99)
    err = np.abs(speed(pred[sample]) - speed(target[sample]))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    images = [
        axes[0].imshow(speed(target[sample]), origin="lower", cmap="viridis", vmax=vmax),
        axes[1].imshow(speed(pred[sample]), origin="lower", cmap="viridis", vmax=vmax),
        axes[2].imshow(err, origin="lower", cmap="magma"),
    ]
    titles = ["Ground truth speed", "CNN prediction", "Absolute error"]
    for ax, title, im in zip(axes, titles, images):
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(out / "prediction_error_heatmap.png", dpi=180)
    plt.close(fig)


def plot_velocity_profile(pred: np.ndarray, target: np.ndarray, out: Path, sample: int) -> None:
    mid = target.shape[-1] // 2
    y = np.linspace(0, 1, target.shape[-2])
    fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    ax.plot(target[sample, 0, :, mid], y, label="ground truth u")
    ax.plot(pred[sample, 0, :, mid], y, "--", label="prediction u")
    ax.set_xlabel("u velocity at x=0.5")
    ax.set_ylabel("y")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(out / "velocity_profile_comparison.png", dpi=180)
    plt.close(fig)


def plot_metric_vs_noise(metrics: pd.DataFrame, out: Path) -> None:
    grouped = metrics.groupby("noise_std", as_index=False).mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(5.5, 4), constrained_layout=True)
    ax.plot(grouped["noise_std"], grouped["rmse"], marker="o", label="RMSE")
    ax.plot(grouped["noise_std"], grouped["divergence_error"], marker="s", label="Divergence error")
    ax.set_xlabel("Input noise standard deviation")
    ax.set_ylabel("Metric value")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(out / "metric_vs_noise.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=Path("results/predictions.npz"))
    parser.add_argument("--metrics", type=Path, default=Path("results/metrics.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_data = np.load(args.predictions)
    metrics = pd.read_csv(args.metrics)
    plot_prediction_triptych(pred_data["pred"], pred_data["target"], args.out_dir, args.sample)
    plot_velocity_profile(pred_data["pred"], pred_data["target"], args.out_dir, args.sample)
    plot_metric_vs_noise(metrics, args.out_dir)
    print(f"Saved figures to {args.out_dir}")


if __name__ == "__main__":
    main()
