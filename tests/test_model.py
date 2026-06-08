"""Tests for model training and evaluation."""

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model_evaluation import compute_metrics
from src.model_training import get_models, save_model, load_model
from src.utils import MODELS_DIR


@pytest.fixture
def synthetic_data():
    """Generate synthetic classification data for testing."""
    X, y = make_classification(
        n_samples=200, n_features=20, n_informative=10,
        n_classes=2, random_state=42, weights=[0.7, 0.3]
    )
    X_train, X_test = X[:160], X[160:]
    y_train, y_test = y[:160], y[160:]
    return X_train, X_test, y_train, y_test


class TestGetModels:
    """Tests for model initialization."""

    def test_returns_three_models(self, synthetic_data):
        _, _, y_train, _ = synthetic_data
        models = get_models(y_train)
        assert len(models) == 3

    def test_model_names(self, synthetic_data):
        _, _, y_train, _ = synthetic_data
        models = get_models(y_train)
        assert "LogisticRegression" in models
        assert "RandomForest" in models
        assert "XGBoost" in models


class TestComputeMetrics:
    """Tests for metric computation."""

    def test_all_metrics_present(self):
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        y_prob = np.array([0.2, 0.8, 0.4, 0.1, 0.9])

        metrics = compute_metrics(y_true, y_pred, y_prob)
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1_score" in metrics
        assert "roc_auc" in metrics

    def test_metrics_range(self):
        y_true = np.array([0, 1, 1, 0, 1, 0, 0, 1])
        y_pred = np.array([0, 1, 0, 0, 1, 1, 0, 1])
        y_prob = np.array([0.1, 0.9, 0.3, 0.2, 0.85, 0.6, 0.15, 0.88])

        metrics = compute_metrics(y_true, y_pred, y_prob)
        for key, val in metrics.items():
            assert 0 <= val <= 1, f"{key} = {val} out of [0, 1] range"

    def test_perfect_predictions(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        y_prob = np.array([0.0, 1.0, 0.0, 1.0])

        metrics = compute_metrics(y_true, y_pred, y_prob)
        assert metrics["accuracy"] == 1.0
        assert metrics["f1_score"] == 1.0


class TestModelTraining:
    """Tests for model training and persistence."""

    def test_models_can_train(self, synthetic_data):
        X_train, X_test, y_train, y_test = synthetic_data
        models = get_models(y_train)

        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            assert len(y_pred) == len(y_test)

    def test_prediction_output_shape(self, synthetic_data):
        X_train, X_test, y_train, _ = synthetic_data
        models = get_models(y_train)

        for name, model in models.items():
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_test)
            assert proba.shape == (X_test.shape[0], 2)

    def test_prediction_probabilities_sum_to_one(self, synthetic_data):
        X_train, X_test, y_train, _ = synthetic_data
        models = get_models(y_train)

        for name, model in models.items():
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_test)
            row_sums = proba.sum(axis=1)
            np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)


class TestModelPersistence:
    """Tests for model save/load."""

    def test_save_and_load(self, synthetic_data, tmp_path):
        X_train, _, y_train, _ = synthetic_data
        models = get_models(y_train)
        model = models["LogisticRegression"]
        model.fit(X_train, y_train)

        # Save
        filepath = tmp_path / "test_model.joblib"
        import joblib
        joblib.dump(model, filepath)

        # Load
        loaded = joblib.load(filepath)
        pred_original = model.predict(X_train[:5])
        pred_loaded = loaded.predict(X_train[:5])
        np.testing.assert_array_equal(pred_original, pred_loaded)
