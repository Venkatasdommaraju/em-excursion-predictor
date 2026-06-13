"""Generate a synthetic but realistic environmental-monitoring (EM) dataset.

Each row is one EM sample taken in a GMP cleanroom. The target ``excursion``
is 1 when the sample exceeds the microbial / particle *action limit*.

The data is 100% synthetic — it contains no real Pfizer data — but the
feature-to-target relationships mirror the genuine drivers of cleanroom
excursions: airborne particle load, personnel, process activity, room grade,
HVAC performance, pressure cascade, and time since the last sanitization.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features import CATEGORY_LEVELS

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "em_samples.csv"


def _z(series: pd.Series) -> np.ndarray:
    """Standardize to mean 0 / std 1 (guards against zero variance)."""
    arr = series.to_numpy(dtype=float)
    return (arr - arr.mean()) / (arr.std() + 1e-9)


def generate(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Return a DataFrame of ``n`` synthetic EM samples with a learnable signal."""
    rng = np.random.default_rng(seed)

    room_grade = rng.choice(CATEGORY_LEVELS["room_grade"], size=n, p=[0.15, 0.30, 0.35, 0.20])
    activity_level = rng.choice(CATEGORY_LEVELS["activity_level"], size=n, p=[0.40, 0.40, 0.20])
    shift = rng.choice(CATEGORY_LEVELS["shift"], size=n, p=[0.60, 0.40])
    sample_type = rng.choice(CATEGORY_LEVELS["sample_type"], size=n, p=[0.35, 0.25, 0.25, 0.15])

    df = pd.DataFrame({
        "room_grade": room_grade,
        "activity_level": activity_level,
        "shift": shift,
        "sample_type": sample_type,
        "differential_pressure_pa": rng.normal(15, 4, n).clip(2, 35),
        "temperature_c": rng.normal(20, 1.5, n).clip(16, 25),
        "relative_humidity_pct": rng.normal(45, 8, n).clip(20, 70),
        "particle_count_05um": rng.lognormal(mean=8.5, sigma=0.8, size=n),
        "personnel_count": rng.poisson(3, n).clip(0, 12),
        "days_since_sanitization": rng.integers(0, 14, n),
        "hvac_airflow_pct": rng.normal(100, 8, n).clip(70, 120),
    })

    # Grade A has the strictest action limits -> most sensitive to excursions.
    grade_effect = df["room_grade"].map({"A": 1.1, "B": 0.4, "C": -0.2, "D": -0.8}).to_numpy()
    activity_effect = df["activity_level"].map({"low": -0.4, "medium": 0.2, "high": 0.9}).to_numpy()
    sample_effect = df["sample_type"].map(
        {"air_passive": -0.2, "air_active": 0.0, "surface": 0.4, "personnel": 0.8}
    ).to_numpy()

    logit = (
        -2.1
        + 0.90 * _z(np.log1p(df["particle_count_05um"]))
        + 0.60 * _z(df["personnel_count"])
        + 0.50 * _z(df["days_since_sanitization"])
        - 0.70 * _z(df["differential_pressure_pa"])
        - 0.40 * _z(df["hvac_airflow_pct"])
        + 0.20 * _z(df["relative_humidity_pct"])
        + grade_effect
        + activity_effect
        + sample_effect
        + rng.normal(0, 0.6, n)  # irreducible noise -> keeps the task realistic
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    df["excursion"] = (rng.uniform(size=n) < prob).astype(int)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the synthetic EM dataset.")
    ap.add_argument("--n", type=int, default=6000, help="number of samples")
    ap.add_argument("--seed", type=int, default=42, help="random seed")
    ap.add_argument("--out", type=str, default=str(DATA_PATH), help="output CSV path")
    args = ap.parse_args()

    df = generate(args.n, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows to {out}  (excursion rate: {df['excursion'].mean():.1%})")


if __name__ == "__main__":
    main()
