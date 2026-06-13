"""Pydantic request/response models for the EM-excursion API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

_EXAMPLE = {
    "room_grade": "A",
    "activity_level": "high",
    "shift": "night",
    "sample_type": "personnel",
    "differential_pressure_pa": 8.0,
    "temperature_c": 21.5,
    "relative_humidity_pct": 58.0,
    "particle_count_05um": 14200.0,
    "personnel_count": 7,
    "days_since_sanitization": 11,
    "hvac_airflow_pct": 86.0,
}


class EMSample(BaseModel):
    """One environmental-monitoring sample to score."""

    room_grade: Literal["A", "B", "C", "D"]
    activity_level: Literal["low", "medium", "high"]
    shift: Literal["day", "night"]
    sample_type: Literal["air_active", "air_passive", "surface", "personnel"]
    differential_pressure_pa: float = Field(..., ge=0, le=60)
    temperature_c: float = Field(..., ge=10, le=35)
    relative_humidity_pct: float = Field(..., ge=0, le=100)
    particle_count_05um: float = Field(..., ge=0)
    personnel_count: int = Field(..., ge=0, le=50)
    days_since_sanitization: int = Field(..., ge=0, le=60)
    hvac_airflow_pct: float = Field(..., ge=0, le=150)

    model_config = {"json_schema_extra": {"example": _EXAMPLE}}


class PredictionResponse(BaseModel):
    excursion_probability: float = Field(..., ge=0, le=1)
    excursion_predicted: bool
    risk_band: Literal["low", "medium", "high"]
    threshold: float
