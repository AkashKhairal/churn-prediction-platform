"""
Data Processing Module.

Handles missing values, outlier detection, encoding, scaling,
and train/test splitting.
"""

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from src.utils import (
    BINARY_FEATURES,
    MULTI_CATEGORY_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    logger,
)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in the dataset.

    - TotalCharges: fill NaN with median
    - Other numeric: fill with median
    - Categorical: fill with mode
    """
    df = df.copy()
    missing_before = df.isnull().sum().sum()

    # TotalCharges: fill with median
    if df["TotalCharges"].isnull().any():
        median_val = df["TotalCharges"].median()
        df["TotalCharges"] = df["TotalCharges"].fillna(median_val)
        logger.info(f"Filled TotalCharges NaNs with median ({median_val:.2f})")

    # Generic numeric imputation
    for col in NUMERIC_FEATURES:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Categorical imputation
    cat_cols = BINARY_FEATURES + MULTI_CATEGORY_FEATURES
    for col in cat_cols:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    missing_after = df.isnull().sum().sum()
    logger.info(f"Missing values: {missing_before} → {missing_after}")

    return df


def detect_outliers(df: pd.DataFrame, columns: list = None) -> pd.DataFrame:
    """
    Detect and flag outliers using the IQR method.

    Args:
        df: Input DataFrame.
        columns: Numeric columns to check. Defaults to NUMERIC_FEATURES.

    Returns:
        DataFrame with an 'is_outlier' boolean column.
    """
    df = df.copy()
    columns = columns or NUMERIC_FEATURES
    outlier_mask = pd.Series(False, index=df.index)

    for col in columns:
        if col not in df.columns:
            continue
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        col_outliers = (df[col] < lower) | (df[col] > upper)
        n_outliers = col_outliers.sum()
        if n_outliers > 0:
            logger.info(f"  {col}: {n_outliers} outliers detected (range: [{lower:.2f}, {upper:.2f}])")
        outlier_mask |= col_outliers

    df["is_outlier"] = outlier_mask
    logger.info(f"Total rows flagged as outliers: {outlier_mask.sum()} ({outlier_mask.mean():.1%})")

    return df


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """Encode the target column (Yes=1, No=0)."""
    df = df.copy()
    le = LabelEncoder()
    df[TARGET_COLUMN] = le.fit_transform(df[TARGET_COLUMN])
    logger.info(f"Target encoded: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    return df


def build_preprocessor(
    numeric_features: list,
    binary_features: list,
    multi_cat_features: list,
) -> ColumnTransformer:
    """
    Build a scikit-learn ColumnTransformer preprocessing pipeline.

    - Numeric: impute median → scale
    - Binary: impute mode → label encode (ordinal)
    - Multi-category: impute mode → one-hot encode
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    binary_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="if_binary", sparse_output=False, handle_unknown="ignore")),
    ])

    multi_cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("bin", binary_pipeline, binary_features),
            ("cat", multi_cat_pipeline, multi_cat_features),
        ],
        remainder="drop",
    )

    return preprocessor


def prepare_data(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, ColumnTransformer, list]:
    """
    Full data preparation pipeline.

    Args:
        df: Raw DataFrame (after ingestion).

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, fitted_preprocessor, feature_names)
    """
    logger.info("═══ Starting Data Preparation ═══")

    # 1. Drop customerID
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # 2. Handle missing values
    df = handle_missing_values(df)

    # 3. Detect outliers (flag but don't remove)
    df = detect_outliers(df)
    df = df.drop(columns=["is_outlier"])

    # 4. Encode target
    df = encode_target(df)

    # 5. Split features and target
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].values

    # 6. Determine which configured features actually exist
    available_numeric = [f for f in NUMERIC_FEATURES if f in X.columns]
    available_binary = [f for f in BINARY_FEATURES if f in X.columns]
    available_multi_cat = [f for f in MULTI_CATEGORY_FEATURES if f in X.columns]

    # 7. Train/test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    logger.info(f"Train set: {X_train.shape[0]} | Test set: {X_test.shape[0]}")

    # 8. Build and fit preprocessor
    preprocessor = build_preprocessor(
        available_numeric, available_binary, available_multi_cat
    )
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # 9. Get feature names
    feature_names = _get_feature_names(preprocessor)
    logger.info(f"Processed feature count: {len(feature_names)}")
    logger.info("═══ Data Preparation Complete ═══")

    return X_train_processed, X_test_processed, y_train, y_test, preprocessor, feature_names


def _get_feature_names(preprocessor: ColumnTransformer) -> list:
    """Extract feature names from the fitted ColumnTransformer."""
    feature_names = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "remainder":
            continue
        if hasattr(transformer, "get_feature_names_out"):
            names = transformer.get_feature_names_out(columns)
        else:
            names = columns
        feature_names.extend(names)
    return list(feature_names)
