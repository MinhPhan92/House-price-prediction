from pathlib import Path
import json
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api import app
import predict_service as svc
from schemas import PropertyInput
from train import main as train_main


METADATA_PATH = Path("model_metadata.json")


def ensure_artifacts():
    if not METADATA_PATH.exists():
        train_main()


def sample_property(**overrides) -> PropertyInput:
    payload = {
        "living_area": 1500,
        "lot_area": 9600,
        "bedrooms": 3,
        "full_baths": 2,
        "half_baths": 1,
        "floors": 2,
        "year_built": 2000,
        "overall_quality": 6,
        "overall_condition": 5,
        "basement_area": 900,
        "garage_cars": 2,
        "neighborhood": "CollgCr",
        "kitchen_quality": "TA",
    }
    payload.update(overrides)
    return PropertyInput(**payload)


def test_model_can_load():
    ensure_artifacts()
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    default_model = metadata["default_model"]
    model = svc.load_model(default_model)
    assert model is not None


def test_dummy_data_prediction_is_numeric():
    ensure_artifacts()
    result = svc.predict(sample_property())
    assert result.predicted_price > 0
    assert result.price_per_sqm > 0
    assert result.assessment in {"low", "reasonable", "high"}


def test_property_validation_rejects_unknown_neighborhood():
    ensure_artifacts()
    errors = svc.validate_property(sample_property(neighborhood="NotARealPlace"))
    assert errors


def test_compare_properties_returns_best_value_index():
    ensure_artifacts()
    comparison = svc.compare_properties(
        [
            sample_property(living_area=1200, overall_quality=5),
            sample_property(living_area=2200, overall_quality=8),
        ]
    )
    assert len(comparison.properties) == 2
    assert 0 <= comparison.best_value_index <= 1


def test_compare_models_returns_all_models():
    ensure_artifacts()
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    results = svc.compare_models(sample_property())
    assert len(results) == len(metadata["models"])


def test_similar_properties_returns_results():
    ensure_artifacts()
    similar_items = svc.similar_properties(sample_property(), top_k=3)
    assert len(similar_items) == 3
    assert similar_items[0].sale_price is not None


@pytest.fixture(scope="module")
def client():
    ensure_artifacts()
    return TestClient(app)


def test_api_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_api_predict(client):
    response = client.post(
        "/predict",
        json={"property": sample_property().model_dump(), "model_name": "xgboost"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_price"] > 0
    assert "reference_range" in body
    assert body["assessment"] in {"low", "reasonable", "high"}


def test_api_compare(client):
    response = client.post(
        "/compare",
        json={
            "properties": [
                sample_property(living_area=1300).model_dump(),
                sample_property(living_area=1800).model_dump(),
            ]
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["properties"]) == 2
    assert "summary" in body
