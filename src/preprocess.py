"""Prepare low-resolution to high-resolution flow reconstruction tensors."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def block_average(fields: np.ndarray, factor: int) -> np.ndarray:
    n, c, h, w = fields.shape
    if h % factor or w % factor:
        raise ValueError("Grid dimensions must be divisible by downsample factor.")
    return fields.reshape(n, c, h // factor, factor, w // factor, factor).mean(axis=(3, 5))


def train_val_test_split(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)
    return {
        "train_idx": idx[:n_train],
        "val_idx": idx[n_train : n_train + n_val],
        "test_idx": idx[n_train + n_val :],
    }


def normalize(train_fields: np.ndarray, all_fields: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = train_fields.mean(axis=(0, 2, 3), keepdims=True)
    std = train_fields.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    return ((all_fields - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw/synthetic_flow.npz"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/flow_superres.npz"))
    parser.add_argument("--downsample", type=int, default=4)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    raw = np.load(args.raw)
    high_res = raw["fields"].astype(np.float32)
    splits = train_val_test_split(len(high_res), args.seed)
    high_res_norm, mean, std = normalize(high_res[splits["train_idx"]], high_res)
    low_res_norm = block_average(high_res_norm, args.downsample)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        x_low=low_res_norm,
        y_high=high_res_norm,
        y_high_physical=high_res,
        params=raw["params"].astype(np.float32),
        coords=raw["coords"].astype(np.float32),
        mean=mean,
        std=std,
        downsample=np.array(args.downsample, dtype=np.int32),
        **splits,
    )
    print(f"Saved processed tensors to {args.out}")


if __name__ == "__main__":
    main()
