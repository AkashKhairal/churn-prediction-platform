"""
Model Evaluation Module.

Computes classification metrics, generates confusion matrices,
ROC curves, and model comparison tables.
"""

from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils import MODELS_DIR, logger


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray = None,
) -> dict:
    """
    Compute all evaluation metrics.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_prob: Predicted probabilities for the positive class.

    Returns:
        Dictionary of metric name → value.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }

    if y_prob is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)

    return metrics


def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = ""):
    """Print a formatted classification report."""
    title = f" Classification Report: {model_name} " if model_name else " Classification Report "
    print(f"\n{'═' * 60}")
    print(f"{title:═^60}")
    print(f"{'═' * 60}")
    print(classification_report(y_true, y_pred, target_names=["No Churn", "Churn"]))


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    save_path: str = None,
) -> None:
    """
    Generate and save a confusion matrix heatmap.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        model_name: Name of the model for the title.
        save_path: Path to save the figure.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        ax=ax, linewidths=0.5,
        annot_kws={"size": 14}
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Confusion matrix saved: {save_path}")
    plt.close()


def plot_roc_curves(
    results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    save_path: str = None,
) -> None:
    """
    Plot ROC curves for all models on a single chart.

    Args:
        results: Dict mapping model_name → (y_true, y_prob).
        save_path: Path to save the figure.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#9b59b6", "#f39c12"]

    for i, (name, (y_true, y_prob)) in enumerate(results.items()):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(
            fpr, tpr,
            color=colors[i % len(colors)],
            linewidth=2.5,
            label=f"{name} (AUC = {auc:.4f})"
        )

    # Diagonal
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random (AUC = 0.5)")

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"ROC curves saved: {save_path}")
    plt.close()


def generate_comparison_table(
    results: Dict[str, dict],
) -> str:
    """
    Generate a formatted model comparison table.

    Args:
        results: Dict mapping model_name → metrics_dict.

    Returns:
        Formatted string table.
    """
    header = f"\n{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1 Score':>10} {'ROC AUC':>10}"
    separator = "─" * 80

    lines = ["\n" + separator, header, separator]
    for name, metrics in results.items():
        line = (
            f"{name:<25} "
            f"{metrics['accuracy']:>10.4f} "
            f"{metrics['precision']:>10.4f} "
            f"{metrics['recall']:>10.4f} "
            f"{metrics['f1_score']:>10.4f} "
            f"{metrics.get('roc_auc', 0):>10.4f}"
        )
        lines.append(line)
    lines.append(separator)

    table = "\n".join(lines)
    print(table)
    return table
