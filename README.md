# Next-Day AQI Category Forecasting for Indian Cities

A supervised machine-learning project to investigate forecasting the next calendar day's AQI category for Indian cities. Work is organized into mentor-approved gates; no dataset has been selected, downloaded, or evaluated yet.

## Current checkpoint

- **Gate 0 — Setup:** repository structure and Python environment.
- Dataset, licence, target definition, and evaluation plan remain pending Gate 1 mentor approval.
- No model performance or data-quality results are claimed in this README.

## Requirements

- Windows with Python 3.11 or newer
- Git

## Setup (PowerShell)

Run from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use this for the current terminal only, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Check the environment:

```powershell
python --version
python -m pip list
```

## Project layout

```text
.
├── Air_Quality_Index.py  # Existing starter file (currently empty)
├── data/
│   ├── raw/              # Downloaded source files; ignored by Git
│   └── processed/        # Derived data; ignored by Git
├── models/               # Generated model artifacts; ignored by Git
├── reports/figures/      # Generated plots; ignored by Git
├── tests/                # Automated tests
├── requirements.txt
└── README.md
```

## Data and credentials policy

Keep Kaggle credentials outside the repository. Raw data and generated datasets/models are ignored by Git by default. Before committing any data or model artifact, verify that its licence and redistribution terms allow it. Dataset assessment is intentionally deferred to Gate 1.
