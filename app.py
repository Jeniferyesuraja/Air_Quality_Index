"""Vaancast historical AQI forecast web application (no training at startup)."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.modeling import CITY, DATE, TARGET, audit_data, load_city_day, make_supervised_frame

ROOT = Path(__file__).resolve().parent
DATA_PATH = Path(os.environ.get("AQI_DATA_PATH", ROOT / "data" / "city_day.csv"))
MODEL_PATH = Path(os.environ.get("AQI_MODEL_PATH", ROOT / "models" / "vaancast.joblib"))
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
LOGGER = logging.getLogger("vaancast")
app = Flask(__name__)

HEALTH_ADVICE = {
    "Good": "Air quality is in the Good category. Continue to follow local public-health guidance.",
    "Satisfactory": "Sensitive people may wish to monitor symptoms and local guidance during prolonged outdoor activity.",
    "Moderate": "Consider reducing prolonged or strenuous outdoor activity if you are unusually sensitive to air pollution.",
    "Poor": "Consider limiting prolonged outdoor exertion, especially for children and people with breathing or heart conditions.",
    "Very Poor": "Avoid prolonged outdoor exertion where possible; follow advice from local health authorities.",
    "Severe": "Avoid outdoor physical activity where possible and follow official local health advisories.",
}


def _get_raw_data() -> pd.DataFrame | None:
    if not DATA_PATH.is_file():
        return None
    try:
        return load_city_day(DATA_PATH)
    except (ValueError, OSError) as exc:
        LOGGER.exception("Unable to load historical AQI dataset: %s", exc)
        return None


def _data_summary(frame: pd.DataFrame | None) -> dict[str, Any]:
    if frame is None:
        return {"available": False, "message": "Historical dataset not installed."}
    audit = audit_data(frame)
    return {
        "available": True,
        "rows": audit["rows"],
        "cities": int(frame[CITY].nunique(dropna=True)),
        "date_min": audit["date_min"],
        "date_max": audit["date_max"],
        "categories": audit["class_counts"],
        "columns": audit["columns"],
    }


def _city_data(frame: pd.DataFrame, city: str) -> pd.DataFrame:
    city_data = frame.loc[frame[CITY].astype("string") == city].copy()
    city_data = city_data.dropna(subset=[DATE]).sort_values(DATE)
    return city_data


def _chart_payload(frame: pd.DataFrame | None, city: str | None) -> dict[str, Any]:
    if frame is None:
        return {"available": False, "message": "Add the real city_day.csv dataset to enable historical charts."}
    cities = sorted(frame[CITY].dropna().astype(str).unique().tolist())
    selected = city if city in cities else (cities[0] if cities else None)
    if selected is None:
        return {"available": False, "message": "No valid city names were found in the dataset."}
    city_frame = _city_data(frame, selected)
    values: dict[str, Any] = {
        "available": True,
        "city": selected,
        "cities": cities,
        "dates": city_frame[DATE].dt.strftime("%Y-%m-%d").tolist(),
        "aqi": [None if pd.isna(value) else float(value) for value in city_frame.get("AQI", pd.Series(index=city_frame.index, dtype=float))],
        "buckets": [None if pd.isna(value) else str(value) for value in city_frame[TARGET]],
        "pollutants": {},
    }
    for column in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3"):
        if column in city_frame.columns:
            vals = pd.to_numeric(city_frame[column], errors="coerce")
            values["pollutants"][column] = [None if pd.isna(value) else float(value) for value in vals]
    return values


@app.get("/")
def home():
    raw = _get_raw_data()
    summary = _data_summary(raw)
    spotlight = None
    cities = sorted(raw[CITY].dropna().astype(str).unique()) if raw is not None else []
    if raw is not None and "AQI" in raw.columns:
        observed = raw.dropna(subset=[DATE]).copy()
        observed["AQI"] = pd.to_numeric(observed["AQI"], errors="coerce")
        observed = observed.dropna(subset=["AQI"])
        if not observed.empty:
            latest = observed.sort_values(DATE).iloc[-1]
            latest_aqi = float(latest["AQI"])
            bucket = None if pd.isna(latest[TARGET]) else str(latest[TARGET])
            spotlight = {
                "city": str(latest[CITY]),
                "aqi": f"{latest_aqi:.0f}",
                "gauge_degrees": min(360, max(0, latest_aqi / 500 * 360)),
                "bucket": bucket,
                "category_class": "category-" + (bucket or "uncategorized").lower().replace(" ", "-"),
                "date": latest[DATE].strftime("%b %d, %Y"),
            }
    return render_template("index.html", summary=summary, cities=cities, spotlight=spotlight)


@app.get("/dashboard")
def dashboard():
    raw = _get_raw_data()
    cities = sorted(raw[CITY].dropna().astype(str).unique()) if raw is not None else []
    selected_city = request.args.get("city", "").strip()
    if selected_city not in cities:
        selected_city = cities[0] if cities else ""
    return render_template("dashboard.html", cities=cities, data_available=raw is not None, selected_city=selected_city)


@app.get("/about")
def about():
    metrics_path = ROOT / "reports" / "metrics.json"
    metrics = None
    if metrics_path.is_file():
        try:
            import json
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            LOGGER.exception("Could not read the generated evaluation report")
    return render_template("about.html", metrics=metrics)


@app.get("/api/overview")
def overview():
    return jsonify(_data_summary(_get_raw_data()))


@app.get("/api/series")
def series():
    requested_city = request.args.get("city", "").strip()
    raw = _get_raw_data()
    if raw is None:
        return jsonify(_chart_payload(None, None)), 200
    available = set(raw[CITY].dropna().astype(str))
    if requested_city and requested_city not in available:
        LOGGER.warning("Rejected chart request for unknown city: %r", requested_city)
        return jsonify({"error": "Choose a city present in the historical dataset."}), 400
    return jsonify(_chart_payload(raw, requested_city or None))


@app.post("/api/forecast")
def forecast():
    payload = request.get_json(silent=True) or request.form
    if not isinstance(payload, Mapping):
        LOGGER.warning("Rejected forecast request: expected an object or form fields")
        return jsonify({"error": "Submit forecast inputs as form fields or a JSON object."}), 400
    raw_city = payload.get("city")
    raw_date = payload.get("date")
    city = raw_city.strip() if isinstance(raw_city, str) else ""
    reference_date = raw_date.strip() if isinstance(raw_date, str) else ""
    if not city or not reference_date:
        LOGGER.warning("Rejected forecast request: missing city or date")
        return jsonify({"error": "Select both a city and a historical reference date."}), 400
    try:
        parsed_date = date.fromisoformat(reference_date)
    except ValueError:
        LOGGER.warning("Rejected forecast request: malformed date %r", reference_date)
        return jsonify({"error": "Enter a valid date in YYYY-MM-DD format."}), 400
    if parsed_date.isoformat() != reference_date:
        LOGGER.warning("Rejected forecast request: date is not YYYY-MM-DD: %r", reference_date)
        return jsonify({"error": "Enter a valid date in YYYY-MM-DD format."}), 400
    if parsed_date > date.today():
        LOGGER.warning("Rejected forecast request: future date %s", parsed_date)
        return jsonify({"error": "This project only supports dates present in its historical data."}), 400

    raw = _get_raw_data()
    if raw is None:
        LOGGER.warning("Forecast requested while historical dataset is unavailable")
        return jsonify({"error": "Historical data is not installed; no forecast can be made."}), 503
    city_frame = _city_data(raw, city)
    if city_frame.empty:
        LOGGER.warning("Rejected forecast request: unknown city %r", city)
        return jsonify({"error": "Choose a city present in the historical dataset."}), 400
    if not (city_frame[DATE].dt.date == parsed_date).any():
        LOGGER.warning("Rejected forecast request: date %s unavailable for %r", parsed_date, city)
        return jsonify({"error": "That date is not present for this city in the historical data."}), 400
    if not MODEL_PATH.is_file():
        LOGGER.warning("Forecast requested but trained model artifact is unavailable")
        return jsonify({"error": "No trained model is installed. Train it after auditing the real data."}), 503

    try:
        supervised, feature_columns, _ = make_supervised_frame(raw)
        row_mask = (supervised[CITY].astype(str) == city) & (supervised[DATE].dt.date == parsed_date)
        sample = supervised.loc[row_mask]
        if sample.empty:
            return jsonify({"error": "A next-calendar-day label is unavailable for that date."}), 400
        bundle = joblib.load(MODEL_PATH)
        if bundle.get("feature_columns") != feature_columns:
            LOGGER.error("Model feature schema does not match the current dataset-derived schema")
            return jsonify({"error": "Model and data feature schemas differ; retrain the model."}), 409
        pipeline = bundle["pipeline"]
        probabilities = pipeline.predict_proba(sample[feature_columns])[0]
        classes = [str(value) for value in pipeline.classes_]
        predicted = classes[int(probabilities.argmax())]
        result = {
            "city": city,
            "reference_date": parsed_date.isoformat(),
            "forecast_date": (parsed_date.fromordinal(parsed_date.toordinal() + 1)).isoformat(),
            "category": predicted,
            "probabilities": [
                {"category": label, "probability": float(value)}
                for label, value in sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True)
            ],
            "health_advice": HEALTH_ADVICE.get(predicted, "Follow local public-health guidance."),
            "historical": True,
            "note": "Historical model estimate, not a live forecast or health diagnosis.",
        }
        LOGGER.info("Historical forecast generated city=%s date=%s class=%s", city, parsed_date, predicted)
        return jsonify(result)
    except Exception:
        LOGGER.exception("Forecast processing failed city=%r date=%r", city, reference_date)
        return jsonify({"error": "Forecast processing failed. Check the application logs."}), 500


@app.errorhandler(404)
def not_found(_error):
    return render_template("error.html", message="That page could not be found."), 404


@app.errorhandler(500)
def server_error(error):
    LOGGER.exception("Unhandled application error: %s", error)
    return render_template("error.html", message="Something went wrong. Check the application logs."), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
