"""Generate synthetic 2D flow-field data for simulation-to-ML experiments.

The fields are not full CFD solves. They are divergence-controlled analytical
velocity fields generated from a stream function, with pressure-like scalar
fields derived from vortex intensity and wall effects. This keeps the dataset
fast to generate while preserving useful physics structure for ML evaluation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def make_grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(0.0, 1.0, size, dtype=np.float32)
    y = np.linspace(0.0, 1.0, size, dtype=np.float32)
    return np.meshgrid(x, y, indexing="xy")


def cavity_stream_function(
    x: np.ndarray,
    y: np.ndarray,
    reynolds: float,
    lid_velocity: float,
    phase: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a smooth lid-driven-cavity-like stream function."""
    re_scale = np.log10(reynolds) / 3.0
    psi = lid_velocity * np.sin(np.pi * x) * np.sin(np.pi * y)
    psi += 0.35 * lid_velocity * re_scale * np.sin(2 * np.pi * x + phase) * np.sin(np.pi * y) ** 2
    psi += 0.20 * lid_velocity * re_scale * np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * y - phase)

    for _ in range(2):
        cx, cy = rng.uniform(0.25, 0.75, size=2)
        amp = rng.uniform(-0.08, 0.08) * lid_velocity * (0.5 + re_scale)
        width = rng.uniform(0.04, 0.12)
        psi += amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * width**2))
    return psi.astype(np.float32)


def velocity_from_stream_function(psi: np.ndarray, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
    # u = d psi / dy, v = -d psi / dx gives near-zero continuous divergence.
    dpsi_dy, dpsi_dx = np.gradient(psi, dy, dx, edge_order=2)
    return dpsi_dy.astype(np.float32), (-dpsi_dx).astype(np.float32)


def pressure_like_field(u: np.ndarray, v: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    speed2 = u**2 + v**2
    wall_term = 0.15 * (1.0 - y) + 0.05 * np.sin(2 * np.pi * x)
    p = wall_term - 0.5 * speed2
    p -= p.mean()
    return p.astype(np.float32)


def apply_cavity_boundaries(u: np.ndarray, v: np.ndarray, lid_velocity: float) -> tuple[np.ndarray, np.ndarray]:
    u = u.copy()
    v = v.copy()
    u[0, :] = 0.0
    u[:, 0] = 0.0
    u[:, -1] = 0.0
    u[-1, :] = lid_velocity
    v[0, :] = 0.0
    v[-1, :] = 0.0
    v[:, 0] = 0.0
    v[:, -1] = 0.0
    return u.astype(np.float32), v.astype(np.float32)


def generate_dataset(
    samples: int,
    grid_size: int,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x, y = make_grid(grid_size)
    dx = float(x[0, 1] - x[0, 0])
    dy = float(y[1, 0] - y[0, 0])

    fields = np.zeros((samples, 3, grid_size, grid_size), dtype=np.float32)
    params = np.zeros((samples, 2), dtype=np.float32)

    for i in range(samples):
        reynolds = float(10 ** rng.uniform(2.0, 3.2))
        lid_velocity = float(rng.uniform(0.7, 1.3))
        phase = float(rng.uniform(0.0, 2 * np.pi))
        psi = cavity_stream_function(x, y, reynolds, lid_velocity, phase, rng)
        u, v = velocity_from_stream_function(psi, dx, dy)
        u, v = apply_cavity_boundaries(u, v, lid_velocity)
        p = pressure_like_field(u, v, x, y)
        fields[i] = np.stack([u, v, p], axis=0)
        params[i] = [reynolds, lid_velocity]

    coords = np.stack([x, y], axis=0).astype(np.float32)
    return {"fields": fields, "params": params, "coords": coords}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("data/raw/synthetic_flow.npz"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    dataset = generate_dataset(args.samples, args.grid_size, args.seed)
    np.savez_compressed(args.out, **dataset)
    print(f"Saved {args.samples} samples to {args.out}")


if __name__ == "__main__":
    main()
