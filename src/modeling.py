"""Training, evaluation, persistence, and prediction helpers."""
import json
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from .config import (
    DATA_PATH, FEATURE_NAME, MODEL_DIR, MODEL_PATH, METRICS_PATH,
    RANDOM_STATE, TEST_SIZE
)
from .data import load_dataset

def train_model(data_path=DATA_PATH, model_path=MODEL_PATH, metrics_path=METRICS_PATH):
    df = load_dataset(data_path)
    X = df[[FEATURE_NAME]]
    y = df["Salary"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": float(mean_squared_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "slope": float(model.coef_[0]),
        "intercept": float(model.intercept_),
        "feature": FEATURE_NAME,
        "target": "Salary",
        "training_experience_min": float(X[FEATURE_NAME].min()),
        "training_experience_max": float(X[FEATURE_NAME].max()),
        "random_state": RANDOM_STATE,
    }
    model_path = __import__("pathlib").Path(model_path)
    metrics_path = __import__("pathlib").Path(metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return model, metrics

def load_model(model_path=MODEL_PATH):
    return joblib.load(model_path)

def predict_salary(model, years_experience):
    if isinstance(years_experience, bool):
        raise ValueError("Years of experience must be a finite number between 0 and 50.")
    try:
        value = float(years_experience)
    except (TypeError, ValueError):
        raise ValueError("Years of experience must be a finite number between 0 and 50.") from None
    if not np.isfinite(value) or value < 0 or value > 50:
        raise ValueError("Years of experience must be a finite number between 0 and 50.")
    import pandas as pd
    prediction = float(model.predict(pd.DataFrame({"YearsExperience": [value]}))[0])
    if not np.isfinite(prediction) or prediction < 0:
        raise ValueError("Model returned an invalid negative or non-finite salary prediction.")
    return prediction
