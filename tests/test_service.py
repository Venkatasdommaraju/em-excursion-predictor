"""API tests for the EM-excursion service.

Run from the project root:  pytest -q
A session fixture trains a model on first run if one isn't present yet.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train import MODEL_PATH, train_and_save  # noqa: E402
from service.main import app  # noqa: E402

client = TestClient(app)

VALID = {
    "room_grade": "B",
    "activity_level": "medium",
    "shift": "day",
    "sample_type": "air_active",
    "differential_pressure_pa": 15.0,
    "temperature_c": 20.0,
    "relative_humidity_pct": 45.0,
    "particle_count_05um": 4800.0,
    "personnel_count": 3,
    "days_since_sanitization": 4,
    "hvac_airflow_pct": 100.0,
}


@pytest.fixture(scope="session", autouse=True)
def ensure_model():
    if not MODEL_PATH.exists():
        train_and_save(save_plots=False)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_valid():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["excursion_probability"] <= 1.0
    assert isinstance(body["excursion_predicted"], bool)
    assert body["risk_band"] in {"low", "medium", "high"}


def test_predict_invalid_enum():
    bad = {**VALID, "room_grade": "Z"}
    assert client.post("/predict", json=bad).status_code == 422


def test_predict_missing_field():
    bad = {k: v for k, v in VALID.items() if k != "temperature_c"}
    assert client.post("/predict", json=bad).status_code == 422


def test_predict_out_of_range():
    bad = {**VALID, "relative_humidity_pct": 250.0}
    assert client.post("/predict", json=bad).status_code == 422


def test_high_risk_scores_above_low_risk():
    """A dirty Grade-A personnel sample should outscore a clean Grade-D one."""
    high = {**VALID, "room_grade": "A", "activity_level": "high",
            "sample_type": "personnel", "particle_count_05um": 20000.0,
            "personnel_count": 9, "days_since_sanitization": 13,
            "differential_pressure_pa": 5.0, "hvac_airflow_pct": 78.0}
    low = {**VALID, "room_grade": "D", "activity_level": "low",
           "sample_type": "air_passive", "particle_count_05um": 1500.0,
           "personnel_count": 0, "days_since_sanitization": 0,
           "differential_pressure_pa": 28.0, "hvac_airflow_pct": 115.0}
    p_high = client.post("/predict", json=high).json()["excursion_probability"]
    p_low = client.post("/predict", json=low).json()["excursion_probability"]
    assert p_high > p_low
