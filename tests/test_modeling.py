from __future__ import annotations

import pandas as pd
import pytest

from src.modeling import CITY, DATE, TARGET, chronological_split, date_grouped_cv_splits, load_city_day, make_supervised_frame


CATEGORIES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
NUMERIC = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "AQI"]


def observations(days: int = 60) -> pd.DataFrame:
    rows = []
    start = pd.Timestamp("2022-01-01")
    for city_index, city in enumerate(("Delhi", "Chennai")):
        for offset in range(days):
            value = float(offset + city_index * 10)
            rows.append(
                {
                    CITY: city,
                    DATE: start + pd.Timedelta(days=offset),
                    **{column: value + i for i, column in enumerate(NUMERIC)},
                    TARGET: CATEGORIES[(offset + city_index) % len(CATEGORIES)],
                }
            )
    return pd.DataFrame(rows)


def test_exact_next_calendar_day_target_and_calendar_lags():
    raw = observations(12)
    raw = raw.loc[~((raw[CITY] == "Delhi") & (raw[DATE] == pd.Timestamp("2022-01-03")))]
    supervised, features, _ = make_supervised_frame(raw)
    delhi = supervised.loc[supervised[CITY] == "Delhi"].set_index(DATE)

    assert delhi.loc[pd.Timestamp("2022-01-01"), "target_date"] == pd.Timestamp("2022-01-02")
    assert delhi.loc[pd.Timestamp("2022-01-01"), TARGET] == CATEGORIES[1]
    assert pd.Timestamp("2022-01-02") not in delhi.index  # Jan 3 observation is absent; no false Jan 4 label.
    assert delhi.loc[pd.Timestamp("2022-01-08"), "PM2.5_lag_7d"] == 0.0
    assert TARGET not in features and "current_bucket" not in features


def test_future_values_do_not_change_current_or_past_features():
    original = observations(12)
    changed = original.copy()
    future = changed[DATE] == pd.Timestamp("2022-01-10")
    changed.loc[future, NUMERIC] = 99999
    first, feature_columns, _ = make_supervised_frame(original)
    second, _, _ = make_supervised_frame(changed)
    first_row = first.loc[first[DATE] == pd.Timestamp("2022-01-09")].iloc[0]
    second_row = second.loc[second[DATE] == pd.Timestamp("2022-01-09")].iloc[0]
    for column in feature_columns:
        if column in NUMERIC or column.endswith("_roll_3d_mean") or column.endswith("_roll_3d_std"):
            left, right = first_row[column], second_row[column]
            if pd.isna(left):
                assert pd.isna(right)
            else:
                assert left == right


def test_time_splits_purge_training_targets_at_validation_boundary():
    supervised, _, _ = make_supervised_frame(observations(60))
    train_idx, test_idx, test_start = chronological_split(supervised)
    assert pd.to_datetime(supervised.iloc[train_idx]["target_date"]).max() < test_start
    assert pd.to_datetime(supervised.iloc[test_idx][DATE]).min() >= test_start

    train = supervised.iloc[train_idx].reset_index(drop=True)
    folds = date_grouped_cv_splits(train)
    assert len(folds) >= 2
    for fit_idx, validation_idx in folds:
        validation_start = pd.to_datetime(train.iloc[validation_idx][DATE]).min()
        assert pd.to_datetime(train.iloc[fit_idx]["target_date"]).max() < validation_start


def test_loader_reports_missing_file_instead_of_fabricating_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="Download city_day.csv"):
        load_city_day(tmp_path / "city_day.csv")


def test_wrong_predictor_type_is_coerced_to_missing_not_used_as_text():
    raw = observations(12)
    raw["PM2.5"] = raw["PM2.5"].astype(object)
    raw.loc[0, "PM2.5"] = "not-a-number"
    supervised, features, _ = make_supervised_frame(raw)
    first = supervised.loc[
        (supervised[CITY] == "Delhi") & (supervised[DATE] == pd.Timestamp("2022-01-01"))
    ]
    assert pd.isna(first.iloc[0]["PM2.5"])
    assert "PM2.5" in features


def test_missing_predictor_fails_with_clear_minimum_count():
    raw = observations(12).drop(columns=["PM2.5", "PM10"])
    with pytest.raises(ValueError, match="at least 6 pollutant/AQI predictors"):
        make_supervised_frame(raw)
