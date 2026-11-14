from fastapi.testclient import TestClient
from app.main import app
import joblib
import pandas as pd
from pathlib import Path


def test_model_loads():
    model_path = Path("models/tuned_random_forest.joblib")
    model = joblib.load(model_path)

    assert model is not None


def test_model_predicts():
    model_path = Path("models/tuned_random_forest.joblib")
    model = joblib.load(model_path)

    sample = pd.DataFrame([{
        "product_category": "Electronics",
        "region": "East",
        "quantity": 2,
        "unit_price": 1500.0,
        "discount": 0.1,
        "payment_method": "Wallet",
        "delivery_days": 3,
        "customer_rating": 4.5
    }])

    prediction = model.predict(sample)

    assert len(prediction) == 1
    assert isinstance(prediction[0], (int, float))

def test_prediction_api():
    client = TestClient(app)

    response = client.post(
        "/predict",
        json={
            "product_category": "Electronics",
            "region": "South",
            "quantity": 2,
            "unit_price": 1500.0,
            "discount": 0.1,
            "payment_method": "Card",
            "delivery_days": 3,
            "customer_rating": 4.5
        }
    )

    assert response.status_code == 200
    assert "predicted_revenue" in response.json()
    assert isinstance(response.json()["predicted_revenue"], float)

def test_invalid_api_input():
    client = TestClient(app)

    response = client.post(
        "/predict",
        json={
            "product_category": "Electronics",
            "region": "South",
            "quantity": "two",
            "unit_price": 1500.0,
            "discount": 0.1,
            "payment_method": "Card",
            "delivery_days": 3,
            "customer_rating": 4.5
        }
    )

    assert response.status_code == 422