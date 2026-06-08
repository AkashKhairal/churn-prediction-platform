"""
Data Ingestion Module.

Handles loading, validation, and basic profiling of the telecom churn dataset.
"""

from pathlib import Path
from typing import Optional

import pandas as pd

from src.utils import DATASET_PATH, TARGET_COLUMN, logger


def load_dataset(filepath: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the churn dataset from CSV with validation.

    Args:
        filepath: Path to the CSV file. Defaults to the configured DATASET_PATH.

    Returns:
        Validated DataFrame.

    Raises:
        FileNotFoundError: If the dataset file doesn't exist.
        ValueError: If required columns are missing.
    """
    filepath = filepath or DATASET_PATH

    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found at {filepath}. "
            f"Run 'python scripts/generate_dataset.py' first."
        )

    logger.info(f"Loading dataset from {filepath}...")
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {df.shape[0]} rows × {df.shape[1]} columns")

    # Validate schema
    _validate_schema(df)

    # Fix types
    df = _fix_types(df)

    return df


def _validate_schema(df: pd.DataFrame) -> None:
    """Validate that the dataset has the expected columns."""
    required_columns = {
        "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
        "tenure", "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
        "PaymentMethod", "MonthlyCharges", "TotalCharges", TARGET_COLUMN
    }
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    logger.info("Schema validation passed ✓")


def _fix_types(df: pd.DataFrame) -> pd.DataFrame:
    """Fix data types (e.g., TotalCharges as numeric)."""
    # TotalCharges may have blank strings — convert to numeric
    if df["TotalCharges"].dtype == object:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        n_coerced = df["TotalCharges"].isna().sum()
        if n_coerced > 0:
            logger.warning(
                f"Coerced {n_coerced} non-numeric TotalCharges to NaN"
            )

    # Ensure SeniorCitizen is int
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    return df


def profile_dataset(df: pd.DataFrame) -> dict:
    """
    Generate a basic profiling report of the dataset.

    Args:
        df: The loaded DataFrame.

    Returns:
        Dictionary with profiling statistics.
    """
    profile = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
        "numeric_stats": df.describe().to_dict(),
        "churn_distribution": df[TARGET_COLUMN].value_counts().to_dict(),
        "churn_rate": (df[TARGET_COLUMN] == "Yes").mean(),
    }

    logger.info("─── Dataset Profile ───")
    logger.info(f"  Shape           : {profile['shape']}")
    logger.info(f"  Churn Rate      : {profile['churn_rate']:.1%}")
    logger.info(f"  Missing Values  : {sum(v > 0 for v in profile['missing_values'].values())} columns")

    return profile
