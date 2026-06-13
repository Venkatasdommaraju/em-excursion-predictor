"""FastAPI service that serves the trained EM-excursion model.

Run from the project root:
    uvicorn service.main:app --reload
Interactive docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from .schemas import EMSample, PredictionResponse

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "model.joblib"
THRESHOLD = 0.5

app = FastAPI(
    title="EM Excursion Predictor",
    version="1.0.0",
    description="Predicts the probability that a GMP cleanroom environmental-"
    "monitoring sample will exceed its action limit (an excursion).",
)

_model = None


def get_model():
    """Lazy-load the fitted pipeline so the app can boot before a model exists."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError("Model not found - run `python train.py` first.")
        _model = joblib.load(MODEL_PATH)
    return _model


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict", response_model=PredictionResponse)
def predict(sample: EMSample) -> PredictionResponse:
    try:
        model = get_model()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    X = pd.DataFrame([sample.model_dump()])
    proba = float(model.predict_proba(X)[:, 1][0])
    band = "high" if proba >= 0.60 else "medium" if proba >= 0.30 else "low"

    return PredictionResponse(
        excursion_probability=round(proba, 4),
        excursion_predicted=proba >= THRESHOLD,
        risk_band=band,
        threshold=THRESHOLD,
    )
