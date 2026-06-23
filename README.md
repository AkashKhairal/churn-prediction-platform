# ChurnGuard: Customer Churn Prediction Platform

This repository contains a customer churn prediction platform built using telecom subscriber data. The system implements a full machine learning pipeline from data ingestion and processing to model training, evaluation, and SHAP-based explainability. The trained models are served via a FastAPI backend, accompanied by an interactive frontend dashboard for real-time predictions.

## Features

- **Multi-Model Pipeline:** Trains and evaluates Logistic Regression, Random Forest, and XGBoost models, automatically selecting the best performer based on ROC AUC.
- **Feature Engineering:** Derives 7 domain-specific features (e.g., spending rates, service bundle count, and tenure groups) to improve classification performance.
- **Explainable AI:** Integrates SHAP (Shapley Additive exPlanations) to explain global feature importance and individual prediction risks.
- **REST API:** FastAPI backend providing endpoints for single and batch predictions, model metadata, and feature importances.
- **Interactive Dashboard:** Simple HTML/CSS/JS interface using Chart.js to visualize churn probability, risk level, and top contributing factors.
- **Experiment Tracking:** MLflow integration to log hyperparameters, training metrics, and model artifacts.
- **Containerized Serving:** Docker and Docker Compose configuration for quick setup and deployment.

---

## Directory Structure

```text
churn-prediction-platform/
├── api/                    # FastAPI web service
│   ├── main.py             # Application entry point
│   ├── routes.py           # API endpoints (predict, info, health)
│   └── schemas.py          # Pydantic input/output schemas
├── src/                    # Core machine learning library
│   ├── data_ingestion.py   # Dataset profiling and loading
│   ├── data_processing.py  # Outlier handling and column transformer pipelines
│   ├── feature_engineering.py # Derived feature calculations
│   ├── model_training.py   # Training logic for LR, RF, and XGBoost
│   ├── model_evaluation.py # Metric calculations and diagnostic plots
│   ├── explainability.py   # SHAP explainer utilities
│   └── utils.py            # Configuration and logging helpers
├── frontend/               # Dashboard assets (HTML, CSS, JS)
├── scripts/                # Entry-point scripts for pipeline execution
│   ├── generate_dataset.py # Synthetic data generation
│   └── train_pipeline.py   # Main training orchestration script
├── tests/                  # Pytest unit and integration tests
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Quick Start

### Prerequisites
- Python 3.10+
- virtualenv (optional but recommended)

### 1. Install Dependencies
```bash
git clone https://github.com/AkashKhairal/churn-prediction-platform.git
cd churn-prediction-platform
pip install -r requirements.txt
```

### 2. Run the Training Pipeline
To generate the dataset, train all three models, run evaluations, compute SHAP values, and save the best model:
```bash
python scripts/train_pipeline.py
```
*Note: This automatically starts a local MLflow run if configured.*

### 3. Start the API Server
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Open the Dashboard
Navigate to `http://localhost:8000/app` in your web browser.

---

## API Endpoints

- **`POST /api/predict`**: Predict churn risk for a single customer.
- **`POST /api/predict/batch`**: Run batch predictions on multiple customers.
- **`GET /api/model/info`**: Retrieve model metadata and training metrics.
- **`GET /api/model/features`**: Get global feature importance rankings.
- **`GET /api/health`**: Simple API health check.

### Example Single Prediction Request
```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.35,
    "TotalCharges": 845.50
  }'
```

---

## Testing
Run the test suite using pytest:
```bash
python -m pytest tests/ -v
```

---

## Docker Deployment
Alternatively, deploy the API and dashboard using Docker Compose:
```bash
docker-compose up --build -d
```
The API will be available at `http://localhost:8000` and the MLflow dashboard at `http://localhost:5000`.
