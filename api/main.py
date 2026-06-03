from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

app = FastAPI(title="Olist Delivery ETA API")

model   = None
COLUMNS = None

def load_model():
    global model, COLUMNS
    if model is None:
        path = Path("./model.pkl")
        if not path.exists():
            raise HTTPException(status_code=503, detail="Model not trained yet. Run train.py first.")
        artifact = joblib.load(path)
        model    = artifact["model"]
        COLUMNS  = artifact["columns"]


class OrderInput(BaseModel):
    freight_value: float
    price: float
    n_items: int = 1
    customer_state: str
    seller_state: str
    product_category_name: str
    order_hour: int = 12
    order_dow: int = 1
    order_month: int = 6
    approval_delay: float = 1.0


@app.post("/predict")
def predict(order: OrderInput):
    load_model()
    row = pd.DataFrame([order.model_dump()])
    X   = pd.get_dummies(row, columns=["customer_state", "seller_state", "product_category_name"])
    X   = X.reindex(columns=COLUMNS, fill_value=0)

    days = float(np.round(model.predict(X)[0], 1))
    return {"predicted_delivery_days": days}


@app.get("/health")
def health():
    return {"status": "ok"}
