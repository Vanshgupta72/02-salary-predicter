"""Dataset loading and validation."""
import numpy as np
import pandas as pd
from .config import DATA_PATH, FEATURE_NAME, TARGET_NAME

def load_dataset(path=DATA_PATH):
    path = str(path)
    df = pd.read_csv(path)
    # The supplied CSV contains an exported index column; it is not a feature.
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    required = {FEATURE_NAME, TARGET_NAME}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df[[FEATURE_NAME, TARGET_NAME]].copy()
    for col in (FEATURE_NAME, TARGET_NAME):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df.isna().any().any():
        raise ValueError("Dataset contains missing or non-numeric values.")
    if not np.isfinite(df[[FEATURE_NAME, TARGET_NAME]].to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains non-finite numeric values.")
    if not (df[FEATURE_NAME] >= 0).all():
        raise ValueError("YearsExperience cannot contain negative values.")
    if not (df[TARGET_NAME] > 0).all():
        raise ValueError("Salary values must be greater than zero.")
    if len(df) < 10:
        raise ValueError("At least 10 valid rows are required for a reliable split.")
    return df
