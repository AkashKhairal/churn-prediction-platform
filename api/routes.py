"""
API Routes for Churn Prediction.

Endpoints:
    POST /predict        — Single customer prediction
    POST /predict/batch  — Batch predictions
    GET  /model/info     — Model metadata & metrics
    GET  /model/features — Feature importance data
    GET  /health         — Health check
"""

import json
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from api.schemas import (
    BatchInput,
    BatchResponse,
    CustomerInput,
    FeatureContribution,
    FeatureImportance,
    HealthResponse,
    ModelInfo,
    PredictionResponse,
)
from src.feature_engineering import engineer_features
from src.utils import (
    BEST_MODEL_FILENAME,
    FEATURE_NAMES_FILENAME,
    MODELS_DIR,
    PREPROCESSOR_FILENAME,
    logger,
)

router = APIRouter()

# ─── Global model state ──────────────────────────────────────────────────────

_model = None
_preprocessor = None
_feature_names = None
_metadata = None


def load_artifacts():
    """Load model, preprocessor, and metadata on startup."""
    global _model, _preprocessor, _feature_names, _metadata

    model_path = MODELS_DIR / BEST_MODEL_FILENAME
    preprocessor_path = MODELS_DIR / PREPROCESSOR_FILENAME
    feature_names_path = MODELS_DIR / FEATURE_NAMES_FILENAME
    metadata_path = MODELS_DIR / "model_metadata.json"

    if not model_path.exists():
        logger.error(f"Model not found at {model_path}. Run training pipeline first.")
        return False

    _model = joblib.load(model_path)
    _preprocessor = joblib.load(preprocessor_path)
    _feature_names = joblib.load(feature_names_path)

    if metadata_path.exists():
        with open(metadata_path) as f:
            _metadata = json.load(f)

    logger.info("Model artifacts loaded successfully ✓")
    return True


def _prepare_input(customer: CustomerInput) -> np.ndarray:
    """
    Convert a single customer input to a processed feature array.
    """
    data = customer.model_dump()

    # Create DataFrame matching the raw format
    df = pd.DataFrame([data])

    # Apply feature engineering
    df = engineer_features(df)

    # Apply preprocessor
    X = _preprocessor.transform(df)
    return X


def _get_risk_level(probability: float) -> str:
    """Classify churn probability into risk levels."""
    if probability < 0.3:
        return "Low"
    elif probability < 0.6:
        return "Medium"
    else:
        return "High"


def _predict_single(customer: CustomerInput) -> PredictionResponse:
    """Run prediction for a single customer."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    X = _prepare_input(customer)
    prediction = int(_model.predict(X)[0])
    probability = float(_model.predict_proba(X)[0][1])

    # Get feature contributions (using model coefficients or feature importances)
    top_features = _get_feature_contributions()

    return PredictionResponse(
        customer_data=customer.model_dump(),
        churn_prediction=prediction,
        churn_probability=round(probability, 4),
        churn_label="Churn" if prediction == 1 else "No Churn",
        risk_level=_get_risk_level(probability),
        top_features=top_features[:10],
    )


def _get_feature_contributions() -> List[FeatureContribution]:
    """Get feature importance from model."""
    if _model is None or _feature_names is None:
        return []

    model_type = type(_model).__name__

    if hasattr(_model, "feature_importances_"):
        importances = _model.feature_importances_
    elif hasattr(_model, "coef_"):
        importances = np.abs(_model.coef_[0])
    else:
        return []

    # Pair with names and sort
    paired = list(zip(_feature_names, importances.tolist()))
    paired.sort(key=lambda x: x[1], reverse=True)

    return [FeatureContribution(feature=name, importance=round(val, 4)) for name, val in paired]


# ─── Routes ──────────────────────────────────────────────────────────────────

@router.post("/predict", response_model=PredictionResponse)
async def predict(customer: CustomerInput):
    """Predict churn probability for a single customer."""
    try:
        return _predict_single(customer)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(batch: BatchInput):
    """Predict churn for multiple customers."""
    try:
        predictions = [_predict_single(c) for c in batch.customers]

        # Summary stats
        probs = [p.churn_probability for p in predictions]
        churn_count = sum(1 for p in predictions if p.churn_prediction == 1)

        summary = {
            "total_customers": len(predictions),
            "predicted_churn": churn_count,
            "predicted_retain": len(predictions) - churn_count,
            "churn_rate": round(churn_count / len(predictions), 4),
            "avg_churn_probability": round(np.mean(probs), 4),
            "max_churn_probability": round(max(probs), 4),
            "min_churn_probability": round(min(probs), 4),
        }

        return BatchResponse(predictions=predictions, summary=summary)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model/info", response_model=ModelInfo)
async def model_info():
    """Get model metadata and metrics."""
    if _metadata is None:
        raise HTTPException(status_code=503, detail="Model metadata not available")

    return ModelInfo(
        model_name=_metadata.get("best_model", "Unknown"),
        metrics=_metadata.get("metrics", {}),
        n_features=_metadata.get("n_features", 0),
        feature_names=_metadata.get("feature_names", []),
    )


@router.get("/model/features", response_model=FeatureImportance)
async def feature_importance():
    """Get feature importance data."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    features = _get_feature_contributions()
    model_name = _metadata.get("best_model", "Unknown") if _metadata else "Unknown"

    return FeatureImportance(features=features, model_name=model_name)


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if _model is not None else "degraded",
        model_loaded=_model is not None,
        version="1.0.0",
    )
