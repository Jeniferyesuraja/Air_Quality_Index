from __future__ import annotations

import app as vaancast


def test_pages_render_without_dataset_or_fake_values(monkeypatch, tmp_path):
    monkeypatch.setattr(vaancast, "DATA_PATH", tmp_path / "missing.csv")
    monkeypatch.setattr(vaancast, "MODEL_PATH", tmp_path / "missing.joblib")
    client = vaancast.app.test_client()
    for path in ("/", "/dashboard", "/about"):
        response = client.get(path)
        assert response.status_code == 200
        assert b"Historical" in response.data or b"historical" in response.data
    home = client.get("/").get_data(as_text=True)
    assert "No sample values are shown." in home
    assert "—" in home


def test_forecast_validation_and_unavailable_data(monkeypatch, tmp_path):
    monkeypatch.setattr(vaancast, "DATA_PATH", tmp_path / "missing.csv")
    monkeypatch.setattr(vaancast, "MODEL_PATH", tmp_path / "missing.joblib")
    client = vaancast.app.test_client()

    missing = client.post("/api/forecast", json={})
    assert missing.status_code == 400
    assert "both a city and a historical reference date" in missing.json["error"]

    wrong_date = client.post("/api/forecast", json={"city": "Delhi", "date": "yesterday"})
    assert wrong_date.status_code == 400
    assert "YYYY-MM-DD" in wrong_date.json["error"]

    wrong_types = client.post("/api/forecast", json={"city": 42, "date": 20200101})
    assert wrong_types.status_code == 400
    assert "both a city and a historical reference date" in wrong_types.json["error"]

    wrong_shape = client.post("/api/forecast", json=["Delhi", "2020-01-01"])
    assert wrong_shape.status_code == 400
    assert "JSON object" in wrong_shape.json["error"]

    unavailable = client.post("/api/forecast", json={"city": "Delhi", "date": "2020-01-01"})
    assert unavailable.status_code == 503
    assert "Historical data is not installed" in unavailable.json["error"]

    overview = client.get("/api/overview")
    assert overview.status_code == 200
    assert overview.json["available"] is False
