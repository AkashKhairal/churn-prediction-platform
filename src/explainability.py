"""
Explainability Module.

SHAP-based model explanations and feature importance analysis.
"""

from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

from src.utils import MODELS_DIR, logger


def compute_shap_values(
    model,
    X: np.ndarray,
    feature_names: list,
    model_name: str = "Model",
    max_samples: int = 500,
) -> Tuple[np.ndarray, shap.Explainer]:
    """
    Compute SHAP values for a trained model.

    Uses TreeExplainer for tree-based models (RF, XGBoost)
    and LinearExplainer for logistic regression.

    Args:
        model: Trained model.
        X: Feature matrix (processed).
        feature_names: List of feature names.
        model_name: Name of the model.
        max_samples: Maximum samples for SHAP computation.

    Returns:
        Tuple of (shap_values, explainer).
    """
    logger.info(f"Computing SHAP values for {model_name}...")

    # Subsample for performance
    if X.shape[0] > max_samples:
        indices = np.random.RandomState(42).choice(
            X.shape[0], max_samples, replace=False
        )
        X_sample = X[indices]
    else:
        X_sample = X

    # Choose explainer based on model type
    model_type = type(model).__name__
    if model_type in ("RandomForestClassifier", "XGBClassifier"):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        # For binary classification, TreeExplainer may return a list
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # positive class
    else:
        # LinearExplainer for logistic regression
        explainer = shap.LinearExplainer(model, X_sample)
        shap_values = explainer.shap_values(X_sample)

    logger.info(f"SHAP values computed: shape={np.array(shap_values).shape}")
    return shap_values, explainer


def plot_shap_summary(
    shap_values: np.ndarray,
    X: np.ndarray,
    feature_names: list,
    model_name: str = "Model",
    save_path: str = None,
    max_display: int = 15,
) -> None:
    """
    Generate a SHAP summary plot (beeswarm).

    Args:
        shap_values: SHAP values array.
        X: Feature matrix (same samples used for SHAP).
        feature_names: Feature names.
        model_name: Model name for title.
        save_path: Path to save the figure.
        max_display: Maximum features to display.
    """
    # Subsample X to match shap_values if needed
    if X.shape[0] > shap_values.shape[0]:
        indices = np.random.RandomState(42).choice(
            X.shape[0], shap_values.shape[0], replace=False
        )
        X = X[indices]

    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_values, X,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
        plot_size=None,
    )
    plt.title(f"SHAP Summary — {model_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"SHAP summary plot saved: {save_path}")
    plt.close()


def plot_feature_importance(
    shap_values: np.ndarray,
    feature_names: list,
    model_name: str = "Model",
    save_path: str = None,
    top_n: int = 15,
) -> Dict[str, float]:
    """
    Plot feature importance based on mean absolute SHAP values.

    Args:
        shap_values: SHAP values array.
        feature_names: Feature names.
        model_name: Model name for title.
        save_path: Path to save the figure.
        top_n: Number of top features to display.

    Returns:
        Dictionary of feature_name → mean_abs_shap_value.
    """
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance = dict(zip(feature_names, mean_abs_shap))

    # Sort and take top N
    sorted_importance = dict(
        sorted(importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    names = list(sorted_importance.keys())[::-1]
    values = list(sorted_importance.values())[::-1]

    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(names)))

    ax.barh(names, values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Mean |SHAP Value|", fontsize=12)
    ax.set_title(
        f"Feature Importance (SHAP) — {model_name}",
        fontsize=14, fontweight="bold"
    )
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Feature importance plot saved: {save_path}")
    plt.close()

    return importance


def get_top_features(
    shap_values: np.ndarray,
    feature_names: list,
    top_n: int = 10,
) -> List[Tuple[str, float]]:
    """
    Get the top N most important features by mean |SHAP|.

    Returns:
        List of (feature_name, importance_score) tuples, sorted descending.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    indices = np.argsort(mean_abs)[::-1][:top_n]
    return [(feature_names[i], float(mean_abs[i])) for i in indices]


def generate_explanation_report(
    model,
    X: np.ndarray,
    feature_names: list,
    model_name: str = "BestModel",
    output_dir: str = None,
) -> dict:
    """
    Generate a complete SHAP explanation report.

    Args:
        model: Trained model.
        X: Processed feature matrix.
        feature_names: Feature names.
        model_name: Model name.
        output_dir: Directory to save plots.

    Returns:
        Dictionary with SHAP analysis results.
    """
    from pathlib import Path
    output_dir = Path(output_dir) if output_dir else MODELS_DIR

    logger.info(f"═══ Generating Explanation Report for {model_name} ═══")

    # Compute SHAP values
    shap_values, explainer = compute_shap_values(
        model, X, feature_names, model_name
    )

    # Summary plot
    plot_shap_summary(
        shap_values, X, feature_names, model_name,
        save_path=str(output_dir / f"shap_summary_{model_name}.png")
    )

    # Feature importance plot
    importance = plot_feature_importance(
        shap_values, feature_names, model_name,
        save_path=str(output_dir / f"feature_importance_{model_name}.png")
    )

    # Top features
    top_features = get_top_features(shap_values, feature_names)

    report = {
        "model_name": model_name,
        "n_samples_explained": shap_values.shape[0],
        "n_features": len(feature_names),
        "top_features": top_features,
        "feature_importance": importance,
    }

    logger.info("Top 10 features by SHAP importance:")
    for fname, fval in top_features:
        logger.info(f"  {fname:<35} {fval:.4f}")

    logger.info("═══ Explanation Report Complete ═══")
    return report
