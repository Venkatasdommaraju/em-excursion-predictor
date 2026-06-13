# EM Excursion Predictor

A GMP-compliant machine-learning microservice that predicts the probability of an **Environmental Monitoring (EM) excursion** in a pharmaceutical cleanroom — whether a sample will exceed its action limit.

Built as a proof-of-concept demonstrating production-grade ML engineering patterns in a regulated (GxP/GMP) life-sciences context.

---

## What it does

Given real-time sensor and operational inputs (room grade, particle counts, HVAC airflow, temperature, humidity, personnel count, days since sanitisation), the service returns:

- **Excursion probability** (0–1)
- **Binary prediction** (excursion / no excursion)
- **Risk band** (`low` / `medium` / `high`)

---

## Tech stack

| Layer | Technology |
|---|---|
| API | FastAPI + Pydantic v2 |
| ML model | scikit-learn pipeline (RandomForest + preprocessing) |
| Data | Synthetic GMP-realistic data generator |
| Container | Docker |
| Tests | pytest + httpx |

---

## Project structure

```
em-excursion-predictor/
├── data_gen.py          # Synthetic cleanroom data generator
├── features.py          # Feature engineering helpers
├── train.py             # Model training script → saves model/model.joblib
├── service/
│   ├── main.py          # FastAPI app (health + predict endpoints)
│   └── schemas.py       # Pydantic request/response models
├── tests/
│   └── test_service.py  # API integration tests
├── requirements.txt
└── Dockerfile
```

---

## Quick start

### 1. Install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### 2. Generate data and train the model

```bash
python data_gen.py   # creates data/em_data.csv
python train.py      # trains model → model/model.joblib
```

### 3. Run the API

```bash
uvicorn service.main:app --reload
```

Interactive docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 4. Run tests

```bash
pytest tests/ -v
```

---

## API reference

### `GET /health`

```json
{ "status": "ok", "model_loaded": true }
```

### `POST /predict`

**Request:**

```json
{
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
  "hvac_airflow_pct": 86.0
}
```

**Response:**

```json
{
  "excursion_probability": 0.7821,
  "excursion_predicted": true,
  "risk_band": "high",
  "threshold": 0.5
}
```

---

## Docker

```bash
docker build -t em-excursion-predictor .
docker run -p 8000:8000 em-excursion-predictor
```

---

## GxP context

Environmental Monitoring is a core GMP requirement in pharmaceutical manufacturing. Excursions trigger investigations, corrective actions, and potential batch failures. Early prediction enables proactive intervention — additional sanitisation or access restriction — before contamination propagates.

This POC demonstrates how ML can augment traditional EM programmes while remaining compatible with 21 CFR Part 11 / Annex 11 principles: audit trails, validated inputs, and human-in-the-loop decision-making.

---

## Author

**Venkata Subbaraju Dommaraju**  
Senior AI/Data Engineer | GxP/GMP Life Sciences | BIOVIA Pipeline Pilot  
[Portfolio](https://venkatasubbarajudommaraju.com)
