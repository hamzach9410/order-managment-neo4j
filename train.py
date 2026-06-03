import pandas as pd
import joblib
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

FEATURES = [
    "order_hour", "order_dow", "order_month",
    "approval_delay", "estimated_days", "carrier_pickup_delay",
    "is_weekend", "is_night_order",
    "carrier_to_estimated_ratio",
]

def train(data_path="./data/merged.csv"):
    df = pd.read_csv(data_path)
    df = df.dropna(subset=FEATURES + ["delivery_days"])

    X = df[FEATURES]
    y = df["delivery_days"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=63, random_state=42)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[__import__("lightgbm").early_stopping(50, verbose=False)],
    )

    preds = model.predict(X_test)
    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"MAE : {mae:.2f} days")
    print(f"RMSE: {rmse:.2f} days")

    joblib.dump({"model": model, "columns": FEATURES}, "./model.pkl")
    print("Model saved to ./model.pkl")
    return model


if __name__ == "__main__":
    train()
