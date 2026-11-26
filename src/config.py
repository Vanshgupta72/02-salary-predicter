"""Project paths and shared configuration."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Salary_dataset.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "salary_model.pkl"
METRICS_PATH = MODEL_DIR / "training_metrics.json"
FEATURE_NAME = "YearsExperience"
TARGET_NAME = "Salary"
RANDOM_STATE = 42
TEST_SIZE = 0.20
