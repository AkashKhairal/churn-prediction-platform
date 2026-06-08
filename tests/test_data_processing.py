"""Tests for data processing module."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_processing import (
    build_preprocessor,
    detect_outliers,
    encode_target,
    handle_missing_values,
)
from src.utils import BINARY_FEATURES, MULTI_CATEGORY_FEATURES, NUMERIC_FEATURES


@pytest.fixture
def sample_df():
    """Create a minimal sample DataFrame for testing."""
    return pd.DataFrame({
        "customerID": ["C001", "C002", "C003", "C004", "C005"],
        "gender": ["Male", "Female", "Male", "Female", "Male"],
        "SeniorCitizen": [0, 1, 0, 0, 1],
        "Partner": ["Yes", "No", "Yes", "No", "Yes"],
        "Dependents": ["No", "No", "Yes", "No", "Yes"],
        "tenure": [1, 34, 2, 45, 72],
        "PhoneService": ["Yes", "Yes", "No", "Yes", "Yes"],
        "MultipleLines": ["No", "Yes", "No phone service", "No", "Yes"],
        "InternetService": ["DSL", "Fiber optic", "No", "DSL", "Fiber optic"],
        "OnlineSecurity": ["No", "Yes", "No internet service", "Yes", "No"],
        "OnlineBackup": ["Yes", "No", "No internet service", "Yes", "Yes"],
        "DeviceProtection": ["No", "Yes", "No internet service", "No", "Yes"],
        "TechSupport": ["No", "No", "No internet service", "Yes", "Yes"],
        "StreamingTV": ["No", "Yes", "No internet service", "No", "Yes"],
        "StreamingMovies": ["No", "No", "No internet service", "Yes", "Yes"],
        "Contract": ["Month-to-month", "One year", "Month-to-month", "Two year", "One year"],
        "PaperlessBilling": ["Yes", "No", "Yes", "No", "Yes"],
        "PaymentMethod": ["Electronic check", "Mailed check", "Electronic check",
                          "Bank transfer (automatic)", "Credit card (automatic)"],
        "MonthlyCharges": [29.85, 56.95, 20.00, 42.30, 89.10],
        "TotalCharges": [29.85, 1889.50, 20.00, 1840.75, 6316.20],
        "Churn": ["Yes", "No", "Yes", "No", "No"],
    })


class TestHandleMissingValues:
    """Tests for handle_missing_values function."""

    def test_fills_numeric_nan(self, sample_df):
        sample_df.loc[0, "TotalCharges"] = np.nan
        result = handle_missing_values(sample_df)
        assert result["TotalCharges"].isnull().sum() == 0

    def test_no_change_when_no_missing(self, sample_df):
        result = handle_missing_values(sample_df)
        assert result.shape == sample_df.shape

    def test_preserves_dtypes(self, sample_df):
        result = handle_missing_values(sample_df)
        assert result["MonthlyCharges"].dtype == np.float64


class TestDetectOutliers:
    """Tests for detect_outliers function."""

    def test_returns_outlier_column(self, sample_df):
        result = detect_outliers(sample_df)
        assert "is_outlier" in result.columns

    def test_outlier_column_is_boolean(self, sample_df):
        result = detect_outliers(sample_df)
        assert result["is_outlier"].dtype == bool

    def test_extreme_values_flagged(self):
        df = pd.DataFrame({
            "tenure": [1, 2, 3, 4, 5],
            "MonthlyCharges": [30, 35, 32, 31, 999],  # 999 is extreme
            "TotalCharges": [30, 700, 960, 1240, 4995],
        })
        result = detect_outliers(df)
        assert result["is_outlier"].sum() >= 1


class TestEncodeTarget:
    """Tests for encode_target function."""

    def test_encodes_yes_no(self, sample_df):
        result = encode_target(sample_df)
        assert set(result["Churn"].unique()) <= {0, 1}

    def test_yes_is_1(self, sample_df):
        result = encode_target(sample_df)
        # "Yes" should map to 1
        yes_mask = sample_df["Churn"] == "Yes"
        assert all(result.loc[yes_mask, "Churn"] == 1)


class TestBuildPreprocessor:
    """Tests for build_preprocessor function."""

    def test_preprocessor_transforms(self, sample_df):
        numeric = [f for f in NUMERIC_FEATURES if f in sample_df.columns]
        binary = [f for f in BINARY_FEATURES if f in sample_df.columns]
        multi = [f for f in MULTI_CATEGORY_FEATURES if f in sample_df.columns]

        preprocessor = build_preprocessor(numeric, binary, multi)
        X = preprocessor.fit_transform(sample_df)

        assert X.shape[0] == sample_df.shape[0]
        assert X.shape[1] > 0

    def test_output_is_numpy(self, sample_df):
        numeric = [f for f in NUMERIC_FEATURES if f in sample_df.columns]
        binary = [f for f in BINARY_FEATURES if f in sample_df.columns]
        multi = [f for f in MULTI_CATEGORY_FEATURES if f in sample_df.columns]

        preprocessor = build_preprocessor(numeric, binary, multi)
        X = preprocessor.fit_transform(sample_df)

        assert isinstance(X, np.ndarray)

    def test_scaled_values_normalized(self, sample_df):
        numeric = [f for f in NUMERIC_FEATURES if f in sample_df.columns]
        preprocessor = build_preprocessor(numeric, [], [])
        X = preprocessor.fit_transform(sample_df)

        # StandardScaler should produce mean ≈ 0, std ≈ 1
        means = np.abs(X.mean(axis=0))
        assert all(m < 1e-10 for m in means)
