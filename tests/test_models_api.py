import numpy as np
import pytest
from fastapi.testclient import TestClient

from housing.api import MODEL_PATH, app
from housing.metrics import report
from housing.models import MODELS, TorchRegressor


def test_metrics_perfect_prediction():
    y = np.log(np.array([100_000.0, 200_000.0, 300_000.0]))
    r = report(y, y)
    assert r["mae_usd"] == 0 and r["r2_log"] == 1 and r["within_10pct"] == 100


@pytest.mark.parametrize("name", list(MODELS))
def test_models_beat_baseline_on_easy_data(name):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5)).astype(np.float32)
    y = 12 + X[:, 0] * 0.5 + rng.normal(scale=0.05, size=400)
    make = MODELS[name]
    model = make(epochs=20) if make is TorchRegressor else make()
    pred = model.fit(X[:300], y[:300]).predict(X[300:])
    r2 = report(y[300:], pred)["r2_log"]
    assert r2 > (-0.1 if name == "median baseline" else 0.8)


client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="train the model first")
def test_predict_reasonable_price():
    body = {"longitude": -122.25, "latitude": 37.85, "housing_median_age": 30, "total_rooms": 2000,
            "total_bedrooms": 400, "population": 1000, "households": 380, "median_income": 5.2,
            "ocean_proximity": "NEAR BAY"}
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    assert 50_000 < r.json()["predicted_value_usd"] < 500_000


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="train the model first")
def test_richer_area_predicts_higher():
    base = {"longitude": -118.3, "latitude": 34.05, "housing_median_age": 25, "total_rooms": 2000,
            "population": 1000, "households": 380, "ocean_proximity": "<1H OCEAN"}
    low = client.post("/predict", json={**base, "median_income": 2.0}).json()["predicted_value_usd"]
    high = client.post("/predict", json={**base, "median_income": 9.0}).json()["predicted_value_usd"]
    assert high > low


def test_rejects_bad_input():
    r = client.post("/predict", json={"longitude": 0, "latitude": 0})
    assert r.status_code == 422
