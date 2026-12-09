# Acoustic Drone Detection

An academic research project for binary **Drone / No Drone** classification from environmental audio. The project is developed by **Büşra Arslan** and **Yağmur Damla Kara** using a focused, single-owner workflow to keep implementation fast and reproducible.

## Research scope

The study will evaluate audio from DADS, ESC-50, and UrbanSound8K. The signal-processing baseline uses mono audio at a target sample rate, fixed-duration segments, STFT-derived Log-Mel spectrograms, and Z-score normalization. A lightweight convolutional neural network (CNN) will be implemented from scratch in PyTorch. No pretrained model or transfer learning is in scope. Training is planned on a Google Colab GPU; local development and the Streamlit demonstration run in Windows with VS Code.

Performance has not yet been measured. No accuracy or other model results are reported at this setup stage.

## Repository layout

```text
configs/                 Experiment configuration
data/                    Dataset policy and local data locations
  raw/                   Downloaded source data (ignored by Git)
  processed/             Derived audio/features (ignored by Git)
  splits/                Split manifests (ignored by Git)
notebooks/               Colab and exploratory notebooks
src/drone_detection/     Installable Python package
app/                     Streamlit demo
scripts/                 Reproducible command-line workflows
tests/                   Lightweight project checks
checkpoints/             Model checkpoints (ignored by Git)
results/                 Figures, metrics, and experiment artifacts
reports/                 Research reports
```

The package is planned to grow into focused modules for preprocessing, feature extraction, dataset handling, augmentation, the model, training, evaluation, and inference. These modules will be added with their actual implementations rather than placeholder files.

## Requirements and installation

Python 3.12 is required. On Windows, create or activate a project `.venv`, then install the project and development tools:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If `.venv` already exists, reuse it and run only the final install command. PyTorch and torchaudio are declared once as project dependencies. Keep them on a compatible release pair and verify both imports and versions after installation. A standard Windows pip install uses CPU wheels; CUDA is not needed for local development. For Colab, use its preconfigured GPU runtime and verify the installed PyTorch/torchaudio pair with `torch.cuda.is_available()` before training. If a fresh Colab runtime needs PyTorch, install a matching pair using the current command from the official PyTorch selector for that runtime; avoid blindly replacing Colab's CUDA-enabled build with a generic package install.

## Configuration

`configs/baseline.yaml` records starting values for audio, features, and training. These are provisional presets and must be reviewed after dataset inspection. They are not claims about an optimized setup.

## Data sources and handling

Dataset sources, storage rules, and leakage considerations are documented in [data/README.md](data/README.md). Audio and derived data are not committed. Dataset downloads and model training have not started.

## Development status and workflow

Current status: repository scaffold, packaging metadata, baseline configuration, and setup checks. No dataset has been downloaded, no model has been trained, and no performance has been evaluated.

Planned sequence:

1. Inspect dataset licenses, labels, recording provenance, and class balance; define leakage-safe group splits.
2. Implement reproducible audio loading, preprocessing, Log-Mel feature generation, and Z-score normalization.
3. Implement the from-scratch CNN, training loop, early stopping, evaluation, and experiment logging.
4. Train on Colab GPU, preserving configuration, split manifests, and small result artifacts for reproducibility.
5. Build a Streamlit demo for single-recording inference and document limitations.

Run the setup checks with `python -m pytest`. Install the app in editable mode so notebooks and scripts can import `drone_detection` from `src/`.
