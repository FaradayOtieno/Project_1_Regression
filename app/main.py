import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from pathlib import Path


app = FastAPI(title="Ecommerce Revenue Prediction API")

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "tuned_random_forest.joblib"
model = joblib.load(MODEL_PATH)

class PredictionInput(BaseModel):
    product_category: str
    region: str
    quantity: int
    unit_price: float
    discount: float
    payment_method: str
    delivery_days: int
    customer_rating: float


@app.post("/predict")

def predict(data: PredictionInput):

    input_data = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_data)

    return {
        "predicted_revenue": round(float(prediction[0]), 2)
    }
