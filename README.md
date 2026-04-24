# Simulation-to-ML Evaluation Pipeline for Physics-Based Flow Prediction

This project builds an end-to-end simulation-driven ML evaluation pipeline for physics-based flow prediction. It generates synthetic 2D flow datasets, trains a neural network for flow-field reconstruction, and evaluates performance using both standard ML metrics and physics-informed metrics such as divergence error and boundary-condition consistency.

The core task is super-resolution for flow fields: predict high-resolution velocity and pressure fields from low-resolution inputs. This mirrors practical simulation-AI workflows where fast or sparse measurements must be reconstructed into richer physical fields.

## Project Highlights

- Synthetic cavity-flow-like data generated from analytical stream functions
- Low-resolution to high-resolution reconstruction task
- CNN model implemented in PyTorch
- Evaluation with L2 error, MAE, RMSE, PSNR, SSIM, divergence error, and boundary-condition violation
- Sim-to-real gap experiment using sensor noise and missing-region corruption
- Visualizations for predictions, error heatmaps, velocity profiles, and metric degradation under noise

## Repository Structure

```text
sim2ml-evaluation/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── generate_data.py
│   ├── preprocess.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── visualize.py
├── notebooks/
│   ├── 01_data_generation.ipynb
│   ├── 02_training.ipynb
│   └── 03_error_analysis.ipynb
├── results/
│   ├── figures/
│   └── metrics.csv
├── README.md
└── requirements.txt
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/generate_data.py --samples 600 --grid-size 64
python src/preprocess.py --downsample 4
python src/train.py --epochs 20
python src/evaluate.py
python src/visualize.py
```

For a fast smoke test:

```bash
python src/generate_data.py --samples 64 --grid-size 32
python src/preprocess.py --downsample 4
python src/train.py --epochs 1 --base-channels 8 --batch-size 8 --cpu
python src/evaluate.py --noise-levels 0.0 0.1 --missing-levels 0.0
python src/visualize.py
```

## Dataset

Each sample contains:

- `u`: x-direction velocity
- `v`: y-direction velocity
- `p`: pressure-like scalar field
- Reynolds number
- lid velocity boundary condition
- grid coordinates

Velocity fields are derived from a stream function, which gives a controlled incompressible-flow structure. Wall boundary conditions are applied to mimic a lid-driven cavity setup.

## ML Task

Input:

- Low-resolution flow field with channels `[u, v, p]`

Output:

- High-resolution flow field with channels `[u, v, p]`

Model:

- Small CNN with bicubic upsampling and residual refinement

## Evaluation Metrics

Standard reconstruction metrics:

- Relative L2 error
- MAE
- RMSE
- PSNR
- SSIM

Physics-informed metrics:

- Divergence error: measures whether predicted velocity fields remain approximately incompressible
- Boundary-condition violation: measures velocity violations at fixed cavity walls

## Sim-to-Real Gap Experiment

The evaluation script corrupts low-resolution inputs with:

- Additive sensor noise
- Missing measurements
- Boundary-condition perturbations

The resulting metrics quantify how prediction quality and physics consistency degrade as the input distribution shifts away from clean simulation data.

## Resume Bullet

Developed an end-to-end simulation-to-ML pipeline in Python/PyTorch to generate synthetic flow datasets, train a CNN-based flow-field reconstruction model, and evaluate model performance using statistical and physics-informed metrics, including RMSE, PSNR, divergence error, and boundary-condition consistency.
