# Predictive Maintenance AI System (basic)

Predicts machine failure probability from telemetry (AI4I 2020 style data) and serves it through a REST API.

## Setup

    pip install -r requirements-dev.txt

## Train

    python train.py

Uses `data/ai4i2020.csv` (UCI AI4I 2020 dataset) if present. Otherwise it generates synthetic data that follows the dataset's published failure rules.
Compares Logistic Regression, Random Forest and HistGradientBoosting, then saves the best model to `model.joblib` and scores to `metrics.json`.

## Run the API

    uvicorn app:app --port 8000

- `GET /health` returns 200 when the model is loaded, 503 otherwise
- `POST /predict` returns failure_probability, failure_predicted, risk_level (LOW / MEDIUM / HIGH), model_version, inference_latency_ms. Invalid input returns 422.
- Interactive docs at `http://localhost:8000/docs`

Example body:

    {"air_temperature": 298.1, "process_temperature": 308.6, "rotational_speed": 1551,
     "torque": 42.8, "tool_wear": 0, "product_type": "M"}

## Test

    pytest

## Docker

    python train.py
    docker build -t predictive-maintenance .
    docker run -p 8000:8000 predictive-maintenance

## CI

`.gitlab-ci.yml` runs tests, trains the model and builds and pushes the Docker image on `main`.
