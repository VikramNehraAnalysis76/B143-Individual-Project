import pandas as pd
import pytest
from fastapi.testclient import TestClient

from common import add_features, risk_level
from data import generate_synthetic

VALID = {
    "air_temperature": 298.1,
    "process_temperature": 308.6,
    "rotational_speed": 1551,
    "torque": 42.8,
    "tool_wear": 0,
    "product_type": "M",
}


@pytest.fixture(scope="module")
def client():
    import app as app_module

    with TestClient(app_module.app) as test_client:
        yield test_client


def test_engineered_features():
    frame = pd.DataFrame([{**VALID}])
    out = add_features(frame)
    assert out["temperature_differential"][0] == pytest.approx(10.5)
    assert out["wear_torque_strain"][0] == 0
    assert out["mechanical_power"][0] == pytest.approx(42.8 * 1551 * 2 * 3.14159265 / 60, rel=1e-4)


def test_synthetic_data_is_reproducible():
    first = generate_synthetic(500, seed=1)
    second = generate_synthetic(500, seed=1)
    assert first.equals(second)
    assert 0 < first["machine_failure"].mean() < 0.2


def test_risk_levels():
    assert risk_level(0.9) == "HIGH"
    assert risk_level(0.2) == "MEDIUM"
    assert risk_level(0.01) == "LOW"


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_valid(client):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["failure_probability"] <= 1
    assert body["risk_level"] in {"LOW", "MEDIUM", "HIGH"}


def test_predict_high_risk(client):
    risky = {**VALID, "tool_wear": 240, "torque": 70, "product_type": "L"}
    response = client.post("/predict", json=risky)
    assert response.status_code == 200
    assert response.json()["risk_level"] == "HIGH"


def test_predict_invalid_returns_422(client):
    response = client.post("/predict", json={**VALID, "rotational_speed": -5})
    assert response.status_code == 422
    response = client.post("/predict", json={**VALID, "product_type": "X"})
    assert response.status_code == 422
