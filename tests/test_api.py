"""Tests for FastAPI endpoints."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.main import app

client = TestClient(app)


SAMPLE_CUSTOMER = {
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
    "TotalCharges": 845.50,
}


class TestHealthEndpoint:
    """Tests for /api/health endpoint."""

    def test_health_returns_200(self):
        res = client.get("/api/health")
        assert res.status_code == 200

    def test_health_has_status(self):
        res = client.get("/api/health")
        data = res.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "version" in data


class TestRootEndpoint:
    """Tests for / endpoint."""

    def test_root_returns_200(self):
        res = client.get("/")
        assert res.status_code == 200

    def test_root_has_name(self):
        res = client.get("/")
        data = res.json()
        assert "name" in data


class TestPredictEndpoint:
    """Tests for /api/predict endpoint."""

    def test_predict_returns_200(self):
        res = client.post("/api/predict", json=SAMPLE_CUSTOMER)
        # Should be 200 if model is loaded, 503 otherwise
        assert res.status_code in [200, 503]

    def test_predict_response_fields(self):
        res = client.post("/api/predict", json=SAMPLE_CUSTOMER)
        if res.status_code == 200:
            data = res.json()
            assert "churn_prediction" in data
            assert "churn_probability" in data
            assert "risk_level" in data
            assert data["churn_prediction"] in [0, 1]
            assert 0 <= data["churn_probability"] <= 1

    def test_predict_invalid_input(self):
        res = client.post("/api/predict", json={"invalid": "data"})
        assert res.status_code == 422  # Validation error


class TestBatchEndpoint:
    """Tests for /api/predict/batch endpoint."""

    def test_batch_returns_200(self):
        payload = {"customers": [SAMPLE_CUSTOMER, SAMPLE_CUSTOMER]}
        res = client.post("/api/predict/batch", json=payload)
        assert res.status_code in [200, 503]

    def test_batch_summary(self):
        payload = {"customers": [SAMPLE_CUSTOMER]}
        res = client.post("/api/predict/batch", json=payload)
        if res.status_code == 200:
            data = res.json()
            assert "predictions" in data
            assert "summary" in data
            assert data["summary"]["total_customers"] == 1


class TestModelEndpoints:
    """Tests for model info and feature endpoints."""

    def test_model_info(self):
        res = client.get("/api/model/info")
        assert res.status_code in [200, 503]
        if res.status_code == 200:
            data = res.json()
            assert "model_name" in data
            assert "metrics" in data

    def test_feature_importance(self):
        res = client.get("/api/model/features")
        assert res.status_code in [200, 503]
        if res.status_code == 200:
            data = res.json()
            assert "features" in data
            assert len(data["features"]) > 0
