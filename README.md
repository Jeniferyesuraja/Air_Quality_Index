# Vaancast — Next-Day AQI Category Forecasting for Indian Cities

Vaancast is an educational Flask application and supervised-learning workflow that estimates the next calendar day's AQI category from historical city observations. It is not a live forecast, official advisory, or medical tool.

## Data status

`data/city_day.csv` was **not present** when this project was implemented. The app deliberately shows empty states instead of fabricated metrics, charts, forecasts, or model scores. Real row counts, schema, missing values, duplicate counts, class balance, test scores, and plots are emitted/generated only after the actual source file is supplied.

The workflow expects Kaggle's `rohanrao/air-quality-data-in-india` dataset and `city_day.csv`. Confirm the dataset's current licence and file details on Kaggle before use or redistribution; no licence permission is claimed here.

## Windows PowerShell setup

From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If activation is blocked in this terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Kaggle authentication and download

Install/configure Kaggle credentials in your user profile—not in this repository. Download your API token from your Kaggle account, then copy `kaggle.json` into `%USERPROFILE%\.kaggle\kaggle.json`. Never commit or share the token.

The dataset is currently absent. From the repository root, download only the requested CSV:

```powershell
kaggle datasets download rohanrao/air-quality-data-in-india --file city_day.csv --path data --unzip
Test-Path .\data\city_day.csv
```

The expected check is `True`. If Kaggle reports authentication or access errors, resolve that on Kaggle; do not put credentials in a command, source file, or Git.

## Run

Start the web app locally:

```powershell
python app.py
```

Open `http://127.0.0.1:5000`. The home, dashboard, and about pages run even if data is absent, but data charts and model forecasts remain unavailable until real data and a trained model exist.
The legacy project entry point also launches the app: `python Air_Quality_Index.py`.

Audit, train, tune, evaluate, and save the selected model (not performed automatically when the app starts):

```powershell
python train.py --data data/city_day.csv
```

The workflow prints source schema, row count, date range, missing values, duplicate City/Date rows, class balance, before/after target-alignment counts, CV selection, untouched test metrics, and failure criteria. It saves `models/vaancast.joblib`, `reports/metrics.json`, and real-data EDA plots under `reports/figures/`. A minimum of 500 aligned rows and six pollutant/AQI predictors is required.

Run the automated tests:

```powershell
python -m pytest -q
```

Test-only handcrafted observations exercise target alignment and leakage protections; they are not project data and are never used to claim model performance.

## Method and leakage safeguards

- The target is the observed `AQI_Bucket` for the **next exact calendar date in the same city**. Missing calendar dates are reindexed; examples without a next-day label are excluded.
- Predictors use today's and earlier pollutant/AQI values, calendar month/season, and city. The current bucket is reserved for the `tomorrow = today` baseline and never enters the fitted model's features.
- Calendar-day lags are 1, 2, 3, and 7 days; rolling means and sample standard deviations cover 3, 7, and 14 days.
- Preprocessing (training-median imputation and train-fitted one-hot encoding) is inside each scikit-learn pipeline.
- The final test period is chronological and untouched during tuning. Training examples whose next-day labels reach the test feature period are purged. Cross-validation is expanding-window, date-grouped, and purged at each validation boundary.
- Random Forest, Gradient Boosting, and HistGradientBoosting are compared using training-only CV macro-F1. The chosen model is tested once against the persistence baseline. A score does not establish safety or future performance.
- Fixed seed: 42. The app loads a saved artifact only; it never trains at startup.

## Project files

- `app.py` — Flask routes and validated historical forecast endpoint
- `src/modeling.py` — audit, feature construction, grouped time splits, pipelines, metrics, and plots
- `train.py` — explicit training command
- `templates/`, `static/` — responsive Vaancast UI, SVG mark/favicon, charts, and browser behavior
- `tests/` — app and leakage/alignment tests
- `render.yaml` — Render free web service configuration (`gunicorn app:app`)

## Render deployment

Connect this GitHub repository to Render and create a Blueprint from `render.yaml`. The service installs pinned requirements and starts with `gunicorn app:app`; it does not train on startup. The raw dataset and model are Git-ignored. To enable actual forecasts on Render, only add the data/model artifacts if their licences allow redistribution, or provide an approved external storage arrangement and configure `AQI_DATA_PATH` / `AQI_MODEL_PATH`. Without those artifacts the deployed pages show an honest no-data state. After deployment, open the Render URL and verify `/`, `/dashboard`, `/about`, and `/api/overview`.

## Responsible-use limits

Historical coverage may be incomplete, uneven across cities, or affected by source measurement/reporting issues. Future conditions can differ from the training period. Category-specific advice is general information only. Always check official current air-quality and health advisories.
