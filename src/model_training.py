"""
Model Training Module.

Trains Logistic Regression, Random Forest, and XGBoost classifiers
with MLflow experiment tracking.
"""

from typing import Dict, Tuple

import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.utils import (
    BEST_MODEL_FILENAME,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    RANDOM_STATE,
    logger,
)


def _calculate_scale_pos_weight(y: np.ndarray) -> float:
    """Calculate scale_pos_weight for imbalanced datasets."""
    neg = (y == 0).sum()
    pos = (y == 1).sum()
    return neg / pos if pos > 0 else 1.0


def get_models(y_train: np.ndarray) -> Dict[str, object]:
    """
    Initialize the three classification models.

    Args:
        y_train: Training labels (for calculating class weight).

    Returns:
        Dictionary mapping model name to model instance.
    """
    scale_pos_weight = _calculate_scale_pos_weight(y_train)

    models = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
            C=1.0,
            solver="lbfgs",
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            use_label_encoder=False,
            n_jobs=-1,
        ),
    }

    return models


def train_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list = None,
) -> Dict[str, Tuple[object, dict]]:
    """
    Train all models with MLflow tracking.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.
        feature_names: List of feature names for logging.

    Returns:
        Dictionary mapping model name to (trained_model, metrics_dict).
    """
    logger.info("═══ Starting Model Training ═══")

    # Setup MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    models = get_models(y_train)
    results = {}

    for name, model in models.items():
        logger.info(f"\n──── Training {name} ────")

        with mlflow.start_run(run_name=name):
            # Log parameters
            params = model.get_params()
            for key, value in params.items():
                try:
                    mlflow.log_param(key, value)
                except Exception:
                    pass  # Skip non-serializable params

            # Train
            model.fit(X_train, y_train)

            # Predictions
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

            # Compute metrics
            from src.model_evaluation import compute_metrics
            metrics = compute_metrics(y_test, y_pred, y_prob)

            # Log metrics
            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(metric_name, metric_value)

            # Log model
            if name == "XGBoost":
                mlflow.xgboost.log_model(model, artifact_path="model")
            else:
                mlflow.sklearn.log_model(model, artifact_path="model")

            # Log feature count
            mlflow.log_param("n_features", X_train.shape[1])

            results[name] = (model, metrics)
            logger.info(f"  {name} → Accuracy: {metrics['accuracy']:.4f} | "
                        f"ROC AUC: {metrics['roc_auc']:.4f}")

    logger.info("═══ Model Training Complete ═══")
    return results


def select_best_model(
    results: Dict[str, Tuple[object, dict]],
    metric: str = "roc_auc",
) -> Tuple[str, object, dict]:
    """
    Select the best model based on a metric.

    Args:
        results: Training results from train_models().
        metric: Metric to optimize for.

    Returns:
        Tuple of (model_name, model_instance, metrics_dict).
    """
    best_name = max(results, key=lambda k: results[k][1][metric])
    best_model, best_metrics = results[best_name]
    logger.info(f"Best model: {best_name} ({metric}={best_metrics[metric]:.4f})")
    return best_name, best_model, best_metrics


def save_model(model: object, filename: str = BEST_MODEL_FILENAME) -> str:
    """Save a trained model to disk."""
    filepath = MODELS_DIR / filename
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filepath)
    logger.info(f"Model saved to {filepath}")
    return str(filepath)


def load_model(filename: str = BEST_MODEL_FILENAME) -> object:
    """Load a trained model from disk."""
    filepath = MODELS_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"Model not found at {filepath}")
    model = joblib.load(filepath)
    logger.info(f"Model loaded from {filepath}")
    return model
