"""
Feature Engineering Module.

Derives new features from existing ones to improve model performance.
"""

import numpy as np
import pandas as pd

from src.utils import SERVICE_FEATURES, logger


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create engineered features from the raw dataset.

    New features:
        - AvgMonthlySpend: TotalCharges / (tenure + 1)
        - tenure_group: Binned tenure into categories
        - TotalServices: Count of subscribed services
        - ChargesPerService: MonthlyCharges / (TotalServices + 1)
        - tenure_monthly_interaction: tenure × MonthlyCharges

    Args:
        df: DataFrame after ingestion and type fixing.

    Returns:
        DataFrame with new features appended.
    """
    df = df.copy()
    logger.info("Engineering features...")

    # 1. Average Monthly Spend
    df["AvgMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)
    logger.info("  + AvgMonthlySpend")

    # 2. Tenure Group (binned)
    bins = [0, 12, 24, 36, 48, 60, 73]
    labels = ["0-12", "13-24", "25-36", "37-48", "49-60", "61-72"]
    df["tenure_group"] = pd.cut(
        df["tenure"], bins=bins, labels=labels, include_lowest=True
    )
    logger.info("  + tenure_group (6 bins)")

    # 3. Total Services Count
    service_cols = [c for c in SERVICE_FEATURES if c in df.columns]
    df["TotalServices"] = 0
    for col in service_cols:
        df["TotalServices"] += df[col].apply(
            lambda x: 1 if x == "Yes" or x == "Fiber optic" or x == "DSL" else 0
        )
    logger.info(f"  + TotalServices (from {len(service_cols)} service columns)")

    # 4. Charges Per Service
    df["ChargesPerService"] = df["MonthlyCharges"] / (df["TotalServices"] + 1)
    logger.info("  + ChargesPerService")

    # 5. Tenure × MonthlyCharges Interaction
    df["tenure_monthly_interaction"] = df["tenure"] * df["MonthlyCharges"]
    logger.info("  + tenure_monthly_interaction")

    # 6. Is new customer (tenure <= 6 months)
    df["IsNewCustomer"] = (df["tenure"] <= 6).astype(int)
    logger.info("  + IsNewCustomer")

    # 7. Has security bundle (OnlineSecurity + DeviceProtection + TechSupport)
    security_cols = ["OnlineSecurity", "DeviceProtection", "TechSupport"]
    available_security = [c for c in security_cols if c in df.columns]
    if available_security:
        df["SecurityBundle"] = sum(
            (df[c] == "Yes").astype(int) for c in available_security
        )
        logger.info(f"  + SecurityBundle (from {len(available_security)} security cols)")

    total_new = 7 if available_security else 6
    logger.info(f"Feature engineering complete: {total_new} new features added")

    return df
