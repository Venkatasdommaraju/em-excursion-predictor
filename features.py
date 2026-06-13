"""Feature schema and preprocessing for the EM-excursion predictor.

A single source of truth for the columns the model consumes, shared by the
training script, the notebook, and the FastAPI service so they never drift.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "excursion"

NUMERIC_FEATURES = [
    "differential_pressure_pa",   # room-to-corridor pressure cascade (Pa)
    "temperature_c",              # cleanroom temperature (deg C)
    "relative_humidity_pct",      # relative humidity (%)
    "particle_count_05um",        # airborne >=0.5um particle count (counts/m3)
    "personnel_count",            # operators present during the sample
    "days_since_sanitization",    # days since last full sanitization
    "hvac_airflow_pct",           # HVAC airflow vs. nominal (%)
]

CATEGORICAL_FEATURES = [
    "room_grade",     # ISO/EU GMP cleanroom grade: A (strictest) .. D
    "activity_level",  # low | medium | high process activity
    "shift",           # day | night
    "sample_type",     # air_active | air_passive | surface | personnel
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CATEGORY_LEVELS = {
    "room_grade": ["A", "B", "C", "D"],
    "activity_level": ["low", "medium", "high"],
    "shift": ["day", "night"],
    "sample_type": ["air_active", "air_passive", "surface", "personnel"],
}


def build_preprocessor() -> ColumnTransformer:
    """Standardize numeric features and one-hot encode categoricals."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
