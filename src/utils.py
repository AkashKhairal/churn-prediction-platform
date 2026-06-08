"""
Shared utilities for the Churn Prediction Platform.

Provides logging configuration, path management, and project-wide constants.
"""

import logging
import os
from pathlib import Path


# ─── Project Paths ────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
DOCS_DIR = PROJECT_ROOT / "docs"

# Ensure directories exist
for d in [DATA_DIR, RAW_DATA_DIR, MODELS_DIR, MLRUNS_DIR, DOCS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ─── Dataset Config ───────────────────────────────────────────────────────────

DATASET_FILENAME = "telco_churn.csv"
DATASET_PATH = RAW_DATA_DIR / DATASET_FILENAME
TARGET_COLUMN = "Churn"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Features by type
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "PaperlessBilling"
]
MULTI_CATEGORY_FEATURES = [
    "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod"
]
SERVICE_FEATURES = [
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies"
]

# Model names
MODEL_NAMES = ["LogisticRegression", "RandomForest", "XGBoost"]
BEST_MODEL_FILENAME = "best_model.joblib"
PREPROCESSOR_FILENAME = "preprocessor.joblib"
FEATURE_NAMES_FILENAME = "feature_names.joblib"


# ─── MLflow Config ────────────────────────────────────────────────────────────

MLFLOW_EXPERIMENT_NAME = "churn-prediction"
MLFLOW_DB_PATH = MLRUNS_DIR / "mlflow.db"
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", f"sqlite:///{MLFLOW_DB_PATH}"
)


# ─── Logging ──────────────────────────────────────────────────────────────────

def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return the project logger."""
    logger = logging.getLogger("churn_prediction")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


logger = setup_logging()
