"""Setup configuration for the churn-prediction-platform package."""

from setuptools import setup, find_packages

setup(
    name="churn-prediction-platform",
    version="1.0.0",
    description="Production-grade Customer Churn Prediction Platform",
    author="ChurnGuard Team",
    python_requires=">=3.9",
    packages=find_packages(),
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "xgboost>=2.0.0",
        "shap>=0.43.0",
        "mlflow>=2.9.0",
        "fastapi>=0.104.0",
        "uvicorn[standard]>=0.24.0",
        "pydantic>=2.5.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "joblib>=1.3.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "httpx>=0.25.0",
            "python-dotenv>=1.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "churn-train=scripts.train_pipeline:run_pipeline",
        ],
    },
)
