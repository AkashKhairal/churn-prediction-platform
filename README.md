# ChurnGuard — Customer Churn Prediction Platform

A **production-grade** machine learning platform for predicting telecom customer churn with explainable AI, interactive dashboard, and containerized deployment.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green?logo=fastapi)
![MLflow](https://img.shields.io/badge/MLflow-2.9+-orange?logo=mlflow)
![Docker](https://img.shields.io/badge/Docker-Ready-blue?logo=docker)

---

## Features

- **3 ML Models** — Logistic Regression, Random Forest, XGBoost with automatic best model selection
- **SHAP Explainability** — Understand *why* customers churn with feature-level explanations
- **Interactive Dashboard** — Premium dark-themed UI with real-time predictions and charts
- **REST API** — FastAPI endpoints for single & batch predictions
- **MLflow Tracking** — Full experiment tracking with metrics, parameters, and artifacts
- **Docker Deployment** — One-command deployment with Docker Compose

---

## Architecture Diagram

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

    style A fill:#6366f1,color:#fff
    style M fill:#10b981,color:#fff
    style R fill:#f59e0b,color:#fff
    style V fill:#8b5cf6,color:#fff
```

---

## Data Flow Diagram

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

    style A fill:#6366f1,color:#fff
    style L fill:#10b981,color:#fff
    style P fill:#f59e0b,color:#fff
```

---

## Quick Start

### 1. Clone & Install

```bash
cd churn-prediction-platform
pip install -r requirements.txt
```

### 2. Train Models

```bash
python scripts/train_pipeline.py
```

This will:
- Generate a synthetic telecom dataset (7,043 customers)
- Engineer 7 new features
- Train 3 models with MLflow tracking
- Evaluate and select the best model
- Generate SHAP explanations
- Save all artifacts to `models/`

### 3. Start the API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Open Dashboard

Navigate to **http://localhost:8000/app** in your browser.

### 5. API Docs

Interactive API documentation at **http://localhost:8000/docs**

---

## Docker Deployment

```bash
# Build and run all services
docker-compose up --build -d

# Services:
#   API:    http://localhost:8000
#   MLflow: http://localhost:5000
```

---

## API Reference

### Predict Churn — `POST /api/predict`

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

**Response:**

```json
{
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

### Other Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/predict` | Single customer prediction |
| `POST` | `/api/predict/batch` | Batch predictions |
| `GET` | `/api/model/info` | Model metadata & metrics |
| `GET` | `/api/model/features` | Feature importance data |
| `GET` | `/api/health` | Health check |

---

## Running Tests

```bash
python -m pytest tests/ -v
```

---

## Project Structure

```
churn-prediction-platform/
├── api/                    # FastAPI backend
│   ├── main.py             # App entry point
│   ├── schemas.py          # Pydantic models
│   └── routes.py           # API endpoints
├── src/                    # ML core
│   ├── data_ingestion.py   # Data loading
│   ├── data_processing.py  # Preprocessing pipeline
│   ├── feature_engineering.py
│   ├── model_training.py   # Train LR, RF, XGB
│   ├── model_evaluation.py # Metrics & charts
│   ├── explainability.py   # SHAP analysis
│   └── utils.py            # Config & utilities
├── frontend/               # Dashboard UI
│   ├── index.html
│   ├── style.css
│   └── app.js
├── scripts/                # Pipeline scripts
│   ├── generate_dataset.py
│   └── train_pipeline.py
├── tests/                  # Unit & API tests
├── models/                 # Saved artifacts
├── data/raw/               # Dataset
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML | scikit-learn, XGBoost, SHAP |
| API | FastAPI, Uvicorn, Pydantic |
| Frontend | HTML/CSS/JS, Chart.js |
| Tracking | MLflow |
| Deployment | Docker, Docker Compose |
| Testing | pytest, httpx |

---

## License

MIT License
