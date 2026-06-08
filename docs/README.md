# ChurnGuard — Technical Documentation

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Data Flow](#data-flow)
- [API Documentation](#api-documentation)
- [Model Details](#model-details)
- [Deployment Guide](#deployment-guide)

---

## Architecture Overview

```mermaid
graph TB
    subgraph Data Layer
        A[Raw CSV Data] --> B[Data Ingestion]
        B --> C[Feature Engineering]
        C --> D[Data Processing]
    end

    subgraph ML Pipeline
        D --> E[Model Training]
        E --> F["Logistic Regression"]
        E --> G["Random Forest"]
        E --> H["XGBoost"]
        F & G & H --> I[Model Evaluation]
        I --> J[Best Model Selection]
        J --> K[SHAP Explainability]
    end

    subgraph Serving Layer
        J --> L["Model Artifacts (.joblib)"]
        L --> M[FastAPI Backend]
        M --> N["POST /api/predict"]
        M --> O["POST /api/predict/batch"]
        M --> P["GET /api/model/info"]
        M --> Q["GET /api/model/features"]
    end

    subgraph Frontend
        N & O & P & Q --> R[Dashboard UI]
        R --> S[KPI Cards]
        R --> T[Charts & Visualizations]
        R --> U[Prediction Form]
    end

    subgraph MLOps
        E --> V[MLflow Tracking]
        V --> W[Experiment Logs]
        V --> X[Model Registry]
    end
```

The platform follows a layered architecture:

1. **Data Layer** — Ingestion, validation, feature engineering, and preprocessing
2. **ML Pipeline** — Multi-model training, evaluation, and selection with SHAP explainability
3. **Serving Layer** — FastAPI REST API serving predictions with loaded model artifacts
4. **Frontend** — Interactive dark-themed dashboard for real-time predictions
5. **MLOps** — MLflow experiment tracking for reproducibility

---

## Data Flow

```mermaid
flowchart LR
    subgraph Input
        A[Customer Data<br/>21 Features] --> B{Data Ingestion}
    end

    subgraph Processing
        B --> C[Schema Validation]
        C --> D[Missing Value<br/>Imputation]
        D --> E[Outlier Detection<br/>IQR Method]
        E --> F[Feature Engineering<br/>+7 New Features]
        F --> G[Encoding<br/>OneHot + Label]
        G --> H[Scaling<br/>StandardScaler]
    end

    subgraph Training
        H --> I[Stratified<br/>Train/Test Split]
        I --> J[Train 3 Models]
        J --> K[Evaluate Metrics<br/>Acc, Prec, Rec, F1, AUC]
        K --> L[Select Best<br/>by ROC AUC]
    end

    subgraph Serving
        L --> M[Save Model<br/>+ Preprocessor]
        M --> N[FastAPI<br/>Load on Startup]
        N --> O[Predict Endpoint]
        O --> P[Churn Probability<br/>+ Risk Level<br/>+ Top Features]
    end
```

### Feature Engineering Details

| Feature | Derivation | Purpose |
|---------|-----------|---------|
| `AvgMonthlySpend` | `TotalCharges / (tenure + 1)` | Normalized spending rate |
| `tenure_group` | Binned into 6 groups | Captures lifecycle stage |
| `TotalServices` | Count of subscribed services | Service engagement level |
| `ChargesPerService` | `MonthlyCharges / (TotalServices + 1)` | Per-service cost |
| `tenure_monthly_interaction` | `tenure × MonthlyCharges` | Interaction feature |
| `IsNewCustomer` | `tenure <= 6` | New customer flag |
| `SecurityBundle` | Count of security services | Security engagement |

---

## API Documentation

### Base URL

```
http://localhost:8000
```

### Endpoints

#### `POST /api/predict` — Single Customer Prediction

Predict churn probability for a single customer.

**Request Body:**

```json
{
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
}
```

**Response (200):**

```json
{
    "customer_data": { ... },
    "churn_prediction": 1,
    "churn_probability": 0.7234,
    "churn_label": "Churn",
    "risk_level": "High",
    "top_features": [
        {"feature": "Contract_Month-to-month", "importance": 0.6191},
        {"feature": "tenure", "importance": 0.2247}
    ]
}
```

#### `POST /api/predict/batch` — Batch Predictions

**Request Body:**

```json
{
    "customers": [
        { ... customer 1 ... },
        { ... customer 2 ... }
    ]
}
```

**Response (200):**

```json
{
    "predictions": [ ... ],
    "summary": {
        "total_customers": 2,
        "predicted_churn": 1,
        "predicted_retain": 1,
        "churn_rate": 0.5,
        "avg_churn_probability": 0.5123,
        "max_churn_probability": 0.7234,
        "min_churn_probability": 0.3012
    }
}
```

#### `GET /api/model/info` — Model Metadata

Returns the best model's name, metrics, feature count, and feature names.

#### `GET /api/model/features` — Feature Importance

Returns sorted feature importance scores from the trained model.

#### `GET /api/health` — Health Check

```json
{
    "status": "healthy",
    "model_loaded": true,
    "version": "1.0.0"
}
```

### Error Codes

| Code | Description |
|------|-------------|
| 200 | Success |
| 422 | Validation error (invalid input) |
| 500 | Internal server error |
| 503 | Model not loaded |

---

## Model Details

### Models Trained

| Model | Key Parameters |
|-------|---------------|
| **Logistic Regression** | `class_weight='balanced'`, `max_iter=1000`, `solver='lbfgs'` |
| **Random Forest** | `n_estimators=200`, `max_depth=10`, `class_weight='balanced'` |
| **XGBoost** | `n_estimators=200`, `max_depth=6`, `scale_pos_weight=auto` |

### Evaluation Metrics

All models are evaluated on:
- **Accuracy** — Overall correctness
- **Precision** — Of predicted churns, how many actually churned
- **Recall** — Of actual churns, how many were caught
- **F1 Score** — Harmonic mean of precision and recall
- **ROC AUC** — Area under the ROC curve (used for best model selection)

### Explainability

SHAP (SHapley Additive exPlanations) is used for model interpretability:
- **TreeExplainer** for Random Forest and XGBoost
- **LinearExplainer** for Logistic Regression
- Summary plots, feature importance charts, and per-prediction explanations

---

## Deployment Guide

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Train models
python scripts/train_pipeline.py

# Start API
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Open dashboard: http://localhost:8000/app
```

### Docker

```bash
# Build and start all services
docker-compose up --build -d

# Services:
#   API:     http://localhost:8000
#   MLflow:  http://localhost:5000

# Stop services
docker-compose down
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MLFLOW_TRACKING_URI` | `sqlite:///mlruns/mlflow.db` | MLflow tracking backend |

---

## Dataset

The platform uses a synthetic telecom churn dataset with:
- **~7,043 customers**
- **21 features** (demographics, services, billing, contract)
- **~26.5% churn rate** (realistic imbalance)

Generated via `scripts/generate_dataset.py` with realistic correlations (e.g., month-to-month contracts have higher churn probability).
