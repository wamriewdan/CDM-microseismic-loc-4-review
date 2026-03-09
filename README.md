# Conditional Diffusion Model for 3-D Microseismic Events Localization
![LOGO](asset/CDM_architecture.jpg)

This project develops and benchmarks **Conditional Diffusion Models (CDM)** for **microseismic event localization** from waveform data, with a **CNN baseline** for comparison.

Key objectives:
- Apply generative diffusion models for seismic event localization from noisy waveforms.
- Benchmark against a CNN baseline.
- Provide reproducible scripts and pre-computed results.

This repository provides reproducible materials for the paper **Conditional Diffusion Model for Robust 3-D Microseismic Event Localization from Noisy Waveforms** by authors **Wamriew D., and Alkhalifa T.**

[Click here](https://kaust.sharepoint.com/:f:/r/sites/M365_Deepwave_Documents/Shared%20Documents/Restricted%20Area/DW0070) to access the Project Report. Authentication to the _Restricted Area_ filespace is required.

# Project structure

```bash
├── CNN_baseline/          # CNN baseline model
│   ├── checkpoints/v2/    # Pre-trained CNN checkpoint (best_model.pth)
│   └── cnn_scripts/       # Model, datasets, training, and evaluation scripts
├── asset/                 # Architecture figure
├── data/                  # Pre-computed results and analysis outputs
│   ├── test_output.pt                       # CDM test predictions (607 MB)
│   ├── cnn_testing_data.pt                  # CNN test set (126 MB)
│   ├── cnn_sensitivity_analysis_data.pt     # Sensitivity test data (564 MB)
│   ├── field_data.pt                        # Real field event data (11 MB)
│   ├── ddim_steps_sensitivity/              # DDIM step-count ablation
│   ├── field_results/                       # Field event localization outputs
│   ├── sensitivity_analysis/               # Noise sensitivity analysis (1.9 GB)
│   ├── uncertainty_quantification/         # UQ with 1000 realizations
│   └── uncertainty_quantification_full_new/ # Full UQ with coordinate outputs
├── model/                 # Pre-trained model checkpoints
│   ├── trained_model.pt        # Conditional Diffusion Model (1.0 GB)
│   └── baseline_cnn_model.pth  # CNN baseline (25 MB)
├── notebooks/             # Jupyter notebooks for reproducing paper results
│   └── reproduce_results_figures.ipynb
├── scripts/               # CDM utility scripts (model factory, testing, visualization)
├── environment.yml        # Conda environment specification
├── install_env.sh         # Environment setup script
└── pyproject.toml         # Project configuration
```

# 📥 Data & Pretrained Models

Pre-computed results and trained model checkpoints are already included in the repository:

- `data/` — contains test predictions, sensitivity analysis results, uncertainty quantification outputs, and field event data
- `model/` — contains trained checkpoints for both the CDM (`trained_model.pt`) and CNN baseline (`baseline_cnn_model.pth`)
- `CNN_baseline/checkpoints/v2/` — contains the CNN checkpoint used in training and evaluation

# Getting started :space_invader: :robot:
## ⚙️ Installation
### Using Conda
Clone the repository:
```bash
git clone https://github.com/DeepWave-KAUST/Conditional-diffusion-4-microseismic-loc-dev.git
cd Conditional-diffusion-4-microseismic-loc-dev
```
To ensure reproducibility of the results, we suggest using the `environment.yml` file when creating an environment.

Create the environment:
```bash
conda env create -f environment.yml
conda activate cdm4msloc
```

Or simply run:
```bash
bash ./install_env.sh
```
It will take some time; if at the end you see the word `Done!` on your terminal you are ready to go.

Remember to always activate the environment by typing:
```bash
conda activate cdm4msloc
```

# 🚀 Usage

Open and run `notebooks/reproduce_results_figures.ipynb` to reproduce all figures and results from the paper. The notebook covers the following experiments end-to-end:

1. **CDM localization results** — load pre-computed predictions from `data/test_output.pt`, extract 3D coordinates from XZ/YZ heatmaps, and compute error metrics (MAE, R²) per axis
2. **Sensitivity analysis** — evaluate CDM robustness across 9 noise levels (1%–100%) and compare against CNN baseline
3. **Uncertainty quantification** — visualize 1000 diffusion realizations per event; report Pearson correlation between localization error and predicted uncertainty (r ≈ 0.98)
4. **CNN baseline evaluation** — load the pre-trained CNN checkpoint, compute metrics, and plot training curves
5. **Field data example** — localize a real-world microseismic event using the trained CDM

## Key Performance Results

| Model | MAE X (m) | MAE Y (m) | MAE Z (m) | R² X | R² Y | R² Z |
|-------|-----------|-----------|-----------|------|------|------|
| CDM   | 18.0      | —         | 21.5      | 0.929| —    | 0.816|
| CNN   | 28.5      | 32.4      | 28.7      | 0.988| 0.990| 0.936|

# 🧪 Project Status

✅ CNN baseline implemented with pre-trained checkpoint (`CNN_baseline/checkpoints/v2/`).

✅ Conditional Diffusion Model trained and evaluated (`model/trained_model.pt`).

✅ Model evaluation, uncertainty quantification, and sensitivity analysis completed.

✅ Field data testing completed.

📊 Upcoming: Deployment for real-time microseismic monitoring.

# 📖 Citation
If you use this work, please cite:
```bibtex
@misc{wamriew2025microseismicCDM,
  title   = {Conditional Diffusion Model for Robust 3-D Microseismic Event Localization from Noisy Waveforms.},
  author  = {Wamriew, Daniel and Alkhalifah, Tariq},
  year    = {2025},
  howpublished = {GitHub Repository},
  url     = {https://github.com/DeepWave-KAUST/Conditional-diffusion-4-microseismic-loc-dev}
}
```

**Disclaimer:** All experiments have been carried out on an Intel(R) Xeon(R) CPU @ 2.10GHz equipped with a single NVIDIA A100 GPU. Different environment configurations may be required for different hardware combinations.
