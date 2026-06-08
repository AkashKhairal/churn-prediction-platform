"""
Synthetic Telecom Customer Churn Dataset Generator.

Generates a realistic dataset (~7,000 rows) with proper correlations
between features and churn probability, mimicking the IBM Telco dataset.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import DATASET_PATH, RAW_DATA_DIR, RANDOM_STATE, logger


def generate_dataset(n_samples: int = 7043, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Generate a synthetic telecom churn dataset with realistic correlations.

    Args:
        n_samples: Number of customer records to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with 21 columns including the Churn target.
    """
    rng = np.random.default_rng(seed)
    logger.info(f"Generating synthetic dataset with {n_samples} samples...")

    # ── Demographics ──────────────────────────────────────────────────────
    gender = rng.choice(["Male", "Female"], size=n_samples)
    senior_citizen = rng.choice([0, 1], size=n_samples, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_samples, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_samples, p=[0.30, 0.70])

    # ── Account Info ──────────────────────────────────────────────────────
    # Tenure: skewed towards short and long tenures
    tenure = np.clip(
        rng.exponential(scale=32, size=n_samples).astype(int), 0, 72
    )

    # Contract type — correlated with tenure
    contract = []
    for t in tenure:
        if t <= 12:
            c = rng.choice(
                ["Month-to-month", "One year", "Two year"], p=[0.75, 0.15, 0.10]
            )
        elif t <= 36:
            c = rng.choice(
                ["Month-to-month", "One year", "Two year"], p=[0.45, 0.35, 0.20]
            )
        else:
            c = rng.choice(
                ["Month-to-month", "One year", "Two year"], p=[0.25, 0.30, 0.45]
            )
        contract.append(c)
    contract = np.array(contract)

    paperless_billing = rng.choice(["Yes", "No"], size=n_samples, p=[0.59, 0.41])
    payment_method = rng.choice(
        [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ],
        size=n_samples,
        p=[0.34, 0.23, 0.22, 0.21]
    )

    # ── Services ──────────────────────────────────────────────────────────
    phone_service = rng.choice(["Yes", "No"], size=n_samples, p=[0.90, 0.10])
    multiple_lines = []
    for ps in phone_service:
        if ps == "No":
            multiple_lines.append("No phone service")
        else:
            multiple_lines.append(rng.choice(["Yes", "No"], p=[0.42, 0.58]))
    multiple_lines = np.array(multiple_lines)

    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n_samples, p=[0.34, 0.44, 0.22]
    )

    # Internet-dependent services
    def internet_dependent_service(internet, yes_prob=0.35):
        result = []
        for inet in internet:
            if inet == "No":
                result.append("No internet service")
            else:
                result.append(rng.choice(["Yes", "No"], p=[yes_prob, 1 - yes_prob]))
        return np.array(result)

    online_security = internet_dependent_service(internet_service, 0.29)
    online_backup = internet_dependent_service(internet_service, 0.34)
    device_protection = internet_dependent_service(internet_service, 0.34)
    tech_support = internet_dependent_service(internet_service, 0.29)
    streaming_tv = internet_dependent_service(internet_service, 0.38)
    streaming_movies = internet_dependent_service(internet_service, 0.39)

    # ── Charges ───────────────────────────────────────────────────────────
    # Monthly charges based on services
    monthly_charges = np.full(n_samples, 20.0)  # base
    monthly_charges += np.where(np.array(phone_service) == "Yes", 10, 0)
    monthly_charges += np.where(np.array(multiple_lines) == "Yes", 10, 0)
    monthly_charges += np.where(np.array(internet_service) == "DSL", 15, 0)
    monthly_charges += np.where(np.array(internet_service) == "Fiber optic", 30, 0)
    monthly_charges += np.where(np.array(online_security) == "Yes", 5, 0)
    monthly_charges += np.where(np.array(online_backup) == "Yes", 5, 0)
    monthly_charges += np.where(np.array(device_protection) == "Yes", 5, 0)
    monthly_charges += np.where(np.array(tech_support) == "Yes", 5, 0)
    monthly_charges += np.where(np.array(streaming_tv) == "Yes", 10, 0)
    monthly_charges += np.where(np.array(streaming_movies) == "Yes", 10, 0)
    # Add noise
    monthly_charges += rng.normal(0, 3, size=n_samples)
    monthly_charges = np.clip(monthly_charges, 18.25, 118.75).round(2)

    # Total charges = monthly * tenure (with some variation)
    total_charges = (monthly_charges * (tenure + 1) *
                     rng.uniform(0.95, 1.05, size=n_samples)).round(2)
    # Introduce ~0.15% blank TotalCharges (mimicking real data issue)
    blank_mask = rng.random(n_samples) < 0.0015
    total_charges_str = total_charges.astype(str)
    total_charges_str[blank_mask] = " "

    # ── Churn Label ───────────────────────────────────────────────────────
    # Churn probability based on realistic factors
    churn_score = np.zeros(n_samples, dtype=float)

    # Month-to-month → high churn
    churn_score += np.where(contract == "Month-to-month", 0.30, 0)
    churn_score += np.where(contract == "One year", -0.10, 0)
    churn_score += np.where(contract == "Two year", -0.25, 0)

    # Short tenure → higher churn
    churn_score += np.where(tenure < 6, 0.15, 0)
    churn_score += np.where(tenure > 48, -0.15, 0)

    # Fiber optic without protection → higher churn
    churn_score += np.where(
        (internet_service == "Fiber optic") & (online_security == "No"), 0.15, 0
    )

    # Electronic check payment → higher churn
    churn_score += np.where(payment_method == "Electronic check", 0.10, 0)

    # Senior citizens churn more
    churn_score += np.where(senior_citizen == 1, 0.08, 0)

    # High monthly charges → more churn
    churn_score += np.where(monthly_charges > 70, 0.08, 0)
    churn_score += np.where(monthly_charges > 90, 0.05, 0)

    # No tech support + fiber → churn
    churn_score += np.where(
        (tech_support == "No") & (internet_service == "Fiber optic"), 0.07, 0
    )

    # Paperless billing → slight churn increase
    churn_score += np.where(np.array(paperless_billing) == "Yes", 0.03, 0)

    # Convert to probability
    churn_prob = 1 / (1 + np.exp(-(churn_score - 0.15) * 4))

    # Generate churn labels
    churn = np.where(rng.random(n_samples) < churn_prob, "Yes", "No")

    # ── Build DataFrame ───────────────────────────────────────────────────
    df = pd.DataFrame({
        "customerID": [f"CUST-{i:05d}" for i in range(1, n_samples + 1)],
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges_str,
        "Churn": churn,
    })

    logger.info(f"Dataset generated: {df.shape[0]} rows × {df.shape[1]} columns")
    logger.info(f"Churn rate: {(churn == 'Yes').mean():.1%}")

    return df


def main():
    """Generate and save the dataset."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_csv(DATASET_PATH, index=False)
    logger.info(f"Dataset saved to {DATASET_PATH}")
    print(f"\n{'='*60}")
    print(f"  Dataset Shape : {df.shape}")
    print(f"  Churn Rate    : {(df['Churn'] == 'Yes').mean():.1%}")
    print(f"  Saved To      : {DATASET_PATH}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
