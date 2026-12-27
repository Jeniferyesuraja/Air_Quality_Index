"""Leakage-conscious next-calendar-day AQI category modelling."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

LOGGER = logging.getLogger(__name__)
RANDOM_STATE = 42
TARGET = "AQI_Bucket"
DATE = "Date"
CITY = "City"
NON_FEATURE_COLUMNS = {DATE, "target_date", TARGET, "current_bucket"}
POLLUTANTS = (
    "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2",
    "O3", "Benzene", "Toluene", "Xylene", "AQI",
)
AQI_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def load_city_day(path: str | Path) -> pd.DataFrame:
    """Load and minimally normalize the real city_day.csv file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download city_day.csv from Kaggle first."
        )
    frame = pd.read_csv(path)
    frame.columns = [str(column).strip() for column in frame.columns]
    required = {CITY, DATE, TARGET}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"city_day.csv is missing required columns: {sorted(missing)}")
    frame[DATE] = pd.to_datetime(frame[DATE], errors="coerce").dt.normalize()
    frame[CITY] = frame[CITY].astype("string").str.strip()
    frame[TARGET] = frame[TARGET].astype("string").str.strip()
    return frame


def audit_data(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize observed schema and data quality without imputing or hiding issues."""
    missing_counts = frame.isna().sum().sort_values(ascending=False)
    class_counts = frame[TARGET].value_counts(dropna=False).sort_index()
    duplicate_count = int(frame.duplicated([CITY, DATE]).sum())
    usable_keys = frame[CITY].notna() & frame[DATE].notna()
    summary: dict[str, Any] = {
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "duplicate_city_date_rows": duplicate_count,
        "invalid_city_or_date_rows": int((~usable_keys).sum()),
        "date_min": frame.loc[usable_keys, DATE].min().date().isoformat() if usable_keys.any() else None,
        "date_max": frame.loc[usable_keys, DATE].max().date().isoformat() if usable_keys.any() else None,
        "missing_counts": {str(k): int(v) for k, v in missing_counts.items()},
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "class_percentages": {
            str(k): float(v * 100 / max(len(frame), 1)) for k, v in class_counts.items()
        },
    }
    return summary


def print_audit(summary: dict[str, Any]) -> None:
    print("\n=== Observed city_day.csv audit ===")
    print(f"Rows: {summary['rows']}")
    print(f"Date range: {summary['date_min']} to {summary['date_max']}")
    print(f"Schema: {', '.join(summary['columns'])}")
    print(f"Duplicate City/Date rows: {summary['duplicate_city_date_rows']}")
    print(f"Invalid City/Date rows: {summary['invalid_city_or_date_rows']}")
    print("Missing values by column:")
    for column, count in summary["missing_counts"].items():
        print(f"  {column}: {count}")
    print("AQI_Bucket class balance:")
    for label, count in summary["class_counts"].items():
        percentage = summary["class_percentages"][label]
        print(f"  {label}: {count} ({percentage:.2f}%)")


def _season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Pre-monsoon"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-monsoon"


def make_supervised_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build one row per city/date with exact-next-day targets and past-only features.

    Reindexing each city to daily frequency makes lags calendar-day lags rather
    than merely previous-observation lags. Target creation is a one-day shift
    after reindexing; gaps therefore never become mislabeled next-day examples.
    """
    required = {CITY, DATE, TARGET}
    if missing := required - set(frame.columns):
        raise ValueError(f"Missing columns required for forecasting: {sorted(missing)}")
    data = frame.copy()
    data[DATE] = pd.to_datetime(data[DATE], errors="coerce").dt.normalize()
    data = data.dropna(subset=[CITY, DATE])
    duplicate_count = int(data.duplicated([CITY, DATE]).sum())
    if duplicate_count:
        LOGGER.warning("Dropping %s duplicate City/Date rows (keeping last).", duplicate_count)
        data = data.drop_duplicates([CITY, DATE], keep="last")
    numeric_columns = [column for column in POLLUTANTS if column in data.columns]
    if len(numeric_columns) < 6:
        raise ValueError(
            f"Need at least 6 pollutant/AQI predictors; found {len(numeric_columns)}: {numeric_columns}"
        )
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    city_frames: list[pd.DataFrame] = []
    for city, city_data in data.groupby(CITY, sort=True, observed=True):
        city_data = city_data.sort_values(DATE).set_index(DATE)
        calendar = pd.date_range(city_data.index.min(), city_data.index.max(), freq="D", name=DATE)
        daily = city_data.reindex(calendar)
        daily[CITY] = str(city)
        daily["current_bucket"] = daily[TARGET]
        month = daily.index.month
        daily["month"] = month.astype(int)
        daily["season"] = [_season(int(value)) for value in month]
        engineered_numeric: list[str] = []
        engineered_columns: dict[str, pd.Series] = {}
        for column in numeric_columns:
            daily[column] = pd.to_numeric(daily[column], errors="coerce")
            engineered_numeric.append(column)
            for lag in (1, 2, 3, 7):
                name = f"{column}_lag_{lag}d"
                engineered_columns[name] = daily[column].shift(lag)
                engineered_numeric.append(name)
            for window in (3, 7, 14):
                mean_name = f"{column}_roll_{window}d_mean"
                std_name = f"{column}_roll_{window}d_std"
                engineered_columns[mean_name] = daily[column].rolling(window, min_periods=1).mean()
                engineered_columns[std_name] = daily[column].rolling(window, min_periods=2).std()
                engineered_numeric.extend((mean_name, std_name))
        if engineered_columns:
            daily = pd.concat(
                [daily, pd.DataFrame(engineered_columns, index=daily.index)], axis=1
            )
        daily[TARGET] = daily[TARGET].shift(-1)
        daily["target_date"] = daily.index.to_series().shift(-1).values
        daily = daily.loc[daily[TARGET].notna()].copy()
        city_frames.append(daily.reset_index())

    if not city_frames:
        raise ValueError("No valid city-day observations remain after date validation.")
    supervised = pd.concat(city_frames, ignore_index=True)
    feature_columns = engineered_numeric + ["month", "season", CITY]
    categorical_columns = ["season", CITY]
    numeric_features = [column for column in feature_columns if column not in categorical_columns]
    return supervised, feature_columns, numeric_features


def chronological_split(
    frame: pd.DataFrame, test_fraction: float = 0.2
) -> tuple[np.ndarray, np.ndarray, pd.Timestamp]:
    """Split chronologically and purge training labels reaching the test feature dates."""
    dates = np.array(sorted(pd.to_datetime(frame[DATE].unique())))
    if len(dates) < 5:
        raise ValueError("At least five distinct origin dates are required for a time split.")
    start_at = min(max(int(len(dates) * (1 - test_fraction)), 1), len(dates) - 1)
    test_start = pd.Timestamp(dates[start_at])
    origin_dates = pd.to_datetime(frame[DATE])
    target_dates = pd.to_datetime(frame["target_date"])
    train_idx = np.flatnonzero((origin_dates < test_start) & (target_dates < test_start))
    test_idx = np.flatnonzero(origin_dates >= test_start)
    if not len(train_idx) or not len(test_idx):
        raise ValueError("Chronological split produced an empty train or test set.")
    return train_idx, test_idx, test_start


def date_grouped_cv_splits(
    train_frame: pd.DataFrame, n_splits: int = 3
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create expanding date-grouped folds, purging labels that reach validation dates."""
    unique_dates = np.array(sorted(pd.to_datetime(train_frame[DATE].unique())))
    if len(unique_dates) <= n_splits:
        raise ValueError(f"Need more than {n_splits} distinct training dates for CV.")
    splitter = TimeSeriesSplit(n_splits=n_splits)
    origin_dates = pd.to_datetime(train_frame[DATE]).reset_index(drop=True)
    target_dates = pd.to_datetime(train_frame["target_date"]).reset_index(drop=True)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for candidate_train, validation in splitter.split(unique_dates):
        validation_start = pd.Timestamp(unique_dates[validation[0]])
        validation_end = pd.Timestamp(unique_dates[validation[-1]])
        valid_idx = np.flatnonzero(
            (origin_dates >= validation_start) & (origin_dates <= validation_end)
        )
        fit_idx = np.flatnonzero(
            (origin_dates < validation_start) & (target_dates < validation_start)
        )
        if len(fit_idx) and len(valid_idx):
            splits.append((fit_idx, valid_idx))
    if len(splits) < 2:
        raise ValueError("Not enough purged date-grouped folds for time-series CV.")
    return splits


def _build_pipeline(estimator: Any, numeric_features: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), numeric_features),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                ["season", CITY],
            ),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocess", preprocessor), ("model", estimator)])


def model_search_spaces(numeric_features: list[str]) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    return {
        "Random Forest": (
            _build_pipeline(
                RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1, class_weight="balanced"),
                numeric_features,
            ),
            {"model__n_estimators": [100], "model__max_depth": [12, None]},
        ),
        "Gradient Boosting": (
            _build_pipeline(
                GradientBoostingClassifier(random_state=RANDOM_STATE), numeric_features
            ),
            {"model__n_estimators": [20], "model__learning_rate": [0.05, 0.1]},
        ),
        "HistGradientBoosting": (
            _build_pipeline(
                HistGradientBoostingClassifier(random_state=RANDOM_STATE), numeric_features
            ),
            {"model__max_iter": [40], "model__learning_rate": [0.05, 0.1]},
        ),
    }


def _metrics(y_true: pd.Series, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    high_risk_labels = [label for label in labels if label in {"Poor", "Very Poor", "Severe"}]
    high_risk_true = pd.Series(y_true).isin(high_risk_labels)
    high_risk_pred = pd.Series(y_pred).isin(high_risk_labels)
    high_risk_recall = (
        float(recall_score(high_risk_true, high_risk_pred, zero_division=0))
        if high_risk_true.any()
        else None
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "confusion_labels": labels,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "poor_or_worse_recall": high_risk_recall,
    }


def train_and_evaluate(
    raw_frame: pd.DataFrame,
    model_path: str | Path = "models/vaancast.joblib",
    report_path: str | Path = "reports/metrics.json",
    figures_dir: str | Path = "reports/figures",
) -> dict[str, Any]:
    """Audit, engineer, tune on chronological folds, test once, and save artifacts."""
    audit = audit_data(raw_frame)
    print_audit(audit)
    supervised, features, numeric_features = make_supervised_frame(raw_frame)
    print(f"Rows before next-day target alignment: {len(raw_frame)}")
    print(f"Usable exact-next-calendar-day rows after alignment: {len(supervised)}")
    print(f"Predictor columns (engineered): {len(features)}")
    if len(supervised) < 500:
        raise ValueError(f"Need at least 500 usable rows; observed {len(supervised)}.")
    unexpected_labels = set(supervised[TARGET].astype(str)) - set(AQI_ORDER)
    if unexpected_labels:
        raise ValueError(f"Unexpected AQI_Bucket labels: {sorted(unexpected_labels)}")

    figures_path = Path(figures_dir)
    figures_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    raw_frame[TARGET].value_counts().reindex(AQI_ORDER).dropna().plot.bar(ax=ax, color="#19C3B1")
    ax.set(title="Observed AQI category counts", xlabel="AQI category", ylabel="Rows")
    fig.tight_layout()
    fig.savefig(figures_path / "class_balance.png", dpi=150)
    plt.close(fig)

    missing = raw_frame.isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    missing[missing > 0].plot.bar(ax=ax, color="#7DD3FC")
    ax.set(title="Observed missing values by column", xlabel="Column", ylabel="Missing rows")
    fig.tight_layout()
    fig.savefig(figures_path / "missing_values.png", dpi=150)
    plt.close(fig)

    if "AQI" in raw_frame.columns:
        monthly = raw_frame[[DATE, "AQI"]].copy()
        monthly["AQI"] = pd.to_numeric(monthly["AQI"], errors="coerce")
        monthly = monthly.dropna(subset=[DATE, "AQI"])
        if not monthly.empty:
            monthly["month"] = monthly[DATE].dt.to_period("M").astype(str)
            monthly = monthly.groupby("month", as_index=False)["AQI"].mean()
            fig, ax = plt.subplots(figsize=(11, 4.5))
            ax.plot(monthly["month"], monthly["AQI"], color="#19C3B1", linewidth=2)
            ax.set(title="Observed monthly mean AQI", xlabel="Month", ylabel="Mean AQI")
            ax.tick_params(axis="x", labelrotation=60)
            fig.tight_layout()
            fig.savefig(figures_path / "monthly_aqi_mean.png", dpi=150)
            plt.close(fig)

    train_idx, test_idx, test_start = chronological_split(supervised)
    train = supervised.iloc[train_idx].reset_index(drop=True)
    test = supervised.iloc[test_idx].reset_index(drop=True)
    cv = date_grouped_cv_splits(train)
    labels = AQI_ORDER.copy()
    macro_f1_scorer = make_scorer(
        f1_score, average="macro", labels=labels, zero_division=0
    )
    cv_results: dict[str, Any] = {}
    searches: dict[str, GridSearchCV] = {}
    for name, (pipeline, parameters) in model_search_spaces(numeric_features).items():
        search = GridSearchCV(
            pipeline,
            parameters,
            scoring=macro_f1_scorer,
            cv=cv[:2],
            refit=True,
            n_jobs=1,
            error_score="raise",
            return_train_score=False,
        )
        search.fit(train[features], train[TARGET].astype(str))
        searches[name] = search
        cv_results[name] = {
            "best_cv_macro_f1": float(search.best_score_),
            "best_parameters": search.best_params_,
            "candidates": [
                {
                    "rank": int(search.cv_results_["rank_test_score"][index]),
                    "mean_cv_macro_f1": float(search.cv_results_["mean_test_score"][index]),
                    "std_cv_macro_f1": float(search.cv_results_["std_test_score"][index]),
                    "parameters": search.cv_results_["params"][index],
                }
                for index in range(len(search.cv_results_["params"]))
            ],
        }
        print(f"{name} CV macro-F1: {search.best_score_:.4f}; params={search.best_params_}")

    # A missing same-day category means persistence has no usable prediction;
    # score it as a non-matching sentinel on the identical test rows.
    baseline_pred = (
        test["current_bucket"]
        .astype("string")
        .fillna("__MissingCurrentBucket__")
        .to_numpy(dtype=str)
    )
    baseline = _metrics(test[TARGET].astype(str), baseline_pred, labels)
    test_results: dict[str, Any] = {}
    test_predictions: dict[str, np.ndarray] = {}
    for name, search in searches.items():
        candidate_predictions = search.predict(test[features])
        test_predictions[name] = candidate_predictions
        test_results[name] = _metrics(test[TARGET].astype(str), candidate_predictions, labels)
    winning_name = max(searches, key=lambda name: searches[name].best_score_)
    winning_search = searches[winning_name]
    predictions = test_predictions[winning_name]
    chosen = _metrics(test[TARGET].astype(str), predictions, labels)

    city_errors = _error_table(test, predictions, CITY)
    season_errors = _error_table(test, predictions, "season")
    failure = {
        "not_better_macro_f1": chosen["macro_f1"] <= baseline["macro_f1"],
        "worse_poor_or_worse_recall": (
            baseline["poor_or_worse_recall"] is not None
            and chosen["poor_or_worse_recall"] is not None
            and chosen["poor_or_worse_recall"] < baseline["poor_or_worse_recall"]
        ),
    }
    metrics = {
        "data_status": "observed",
        "rows_before_alignment": int(len(raw_frame)),
        "usable_rows": int(len(supervised)),
        "feature_count": int(len(features)),
        "feature_columns": features,
        "test_start_origin_date": test_start.date().isoformat(),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "cv": cv_results,
        "selected_model": winning_name,
        "selection_rule": "highest purged, date-grouped training CV macro-F1",
        "baseline": baseline,
        "model_test_results": test_results,
        "selected_test": chosen,
        "failure_criteria": failure,
        "errors_by_city": city_errors,
        "errors_by_season": season_errors,
        "audit": audit,
    }
    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": winning_search.best_estimator_,
            "feature_columns": features,
            "numeric_features": numeric_features,
            "selected_model": winning_name,
            "metrics": metrics,
            "historical_only": True,
        },
        model_file,
    )
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    print("\n=== Untouched chronological test ===")
    print(f"Baseline accuracy / macro-F1: {baseline['accuracy']:.4f} / {baseline['macro_f1']:.4f}")
    print(f"{winning_name} accuracy / macro-F1: {chosen['accuracy']:.4f} / {chosen['macro_f1']:.4f}")
    print(f"Failure criteria: {failure}")
    print(f"Saved model: {model_file}")
    print(f"Saved report: {report_file}")
    return metrics


def _error_table(test: pd.DataFrame, predictions: np.ndarray, group: str) -> list[dict[str, Any]]:
    evaluation = test[[group, TARGET]].copy()
    evaluation["predicted"] = predictions
    evaluation["correct"] = evaluation[TARGET].astype(str) == evaluation["predicted"]
    grouped = evaluation.groupby(group, dropna=False, observed=True)
    return [
        {
            group: str(name),
            "rows": int(len(values)),
            "accuracy": float(values["correct"].mean()),
            "macro_f1": float(
                f1_score(
                    values[TARGET].astype(str),
                    values["predicted"],
                    labels=AQI_ORDER,
                    average="macro",
                    zero_division=0,
                )
            ),
            "errors": int((~values["correct"]).sum()),
        }
        for name, values in grouped
    ]
