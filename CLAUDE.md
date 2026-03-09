# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository implements and benchmarks **Conditional Diffusion Models (CDM)** for **3D microseismic event localization** from seismic waveform data, alongside a CNN baseline for comparison. The CDM is under active development; the CNN baseline has a trained checkpoint.

Paper: *Conditional Diffusion Model for Robust 3-D Microseismic Event Localization from Noisy Waveforms* — Wamriew D. & Alkhalifah T.

## Environment Setup

```bash
# Create and activate conda environment
conda env create -f environment.yml
conda activate cdm4msloc

# Or use the install script
bash ./install_env.sh
conda activate cdm4msloc
```

Key dependencies: Python 3.12.5, PyTorch 2.3.1 (CUDA 11.8), NumPy, SciPy, Scikit-learn, einops, OpenCV, Matplotlib.

## Running Experiments

```bash
# Train the diffusion model
python train.py --config configs/train_config.yaml

# Reproduce paper results (main workflow)
jupyter notebook notebooks/reproduce_results_figures.ipynb

# CNN baseline: open notebooks in CNN_baseline/ for training/testing
```

**Data & Models:** `data/` and `model/` directories are intentionally empty — download separately from the project maintainer and place there.

## Architecture

### Two-Component System

**A. Conditional Diffusion Model (CDM)** — `scripts/`
- U-Net backbone conditioned on seismic waveforms
- Input: 66 channels (3 seismic components × 22 time samples)
- Output: 2-channel heatmaps (XZ and YZ projections of the 3D event location)
- 1000 diffusion steps with cosine noise schedule; DDIM sampling with respacing
- Predicts x_start (original sample); MSE loss
- Channel multipliers: (1, 2, 4, 8, 16); attention at resolutions 4, 8, 16

**B. CNN Baseline** — `CNN_baseline/`
- Lightweight 2D CNN regressor (6 conv layers + 2 FC layers)
- Directly regresses 3D coordinates from waveform input
- Pretrained checkpoint at `CNN_baseline/checkpoints/v2/`

### Data Flow
```
Seismic Waveforms (66-channel tensor)
    → CDM (heatmaps) or CNN (direct coordinates)
    → Subpixel peak refinement (Gaussian interpolation)
    → Final 3D event coordinates
```

### Key Files

| File | Role |
|------|------|
| `scripts/script_util.py` | CDM model factory, diffusion config, CLI argument utilities |
| `scripts/test_util.py` | Inference, heatmap-to-coordinate inversion, error metrics, UQ visualization |
| `CNN_baseline/cnn_scripts/baselineCNN.py` | `CNN2DRegressor` model definition |
| `CNN_baseline/cnn_scripts/datasets.py` | Dataset classes and DataLoader builders |
| `CNN_baseline/cnn_scripts/train_util.py` | Training loop, `ZNormLoss`, label normalization |
| `CNN_baseline/cnn_scripts/test_util.py` | CNN inference, sensitivity analysis, metrics |
| `notebooks/reproduce_results_figures.ipynb` | End-to-end results reproduction |

### CDM Model Configuration (defaults in `script_util.py`)
- `model_and_diffusion_defaults()` — all hyperparameters with sensible defaults
- `create_model_and_diffusion()` — instantiates U-Net + diffusion process
- `create_gaussian_diffusion()` — configures noise schedule and loss type

### Evaluation Utilities (`scripts/test_util.py`)
- `get_coordinates_from_heatmap()` — converts output heatmaps to real-world 3D coordinates
- `subpixel_peak_offset()` — sub-pixel refinement using Gaussian peak fitting
- `compute_error_metrics()` — MSE, R², MAE
- `plot_uncertainty_quantification()` — multi-sample UQ visualization

## Hardware Note

All experiments were run on Intel Xeon CPU + NVIDIA A100 GPU. Different hardware may require environment adjustments.
