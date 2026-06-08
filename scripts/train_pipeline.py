"""
End-to-End Training Pipeline.

Orchestrates: data generation → ingestion → feature engineering →
processing → training → evaluation → explainability → model saving.
"""

import json
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    DATASET_PATH,
    FEATURE_NAMES_FILENAME,
    MODELS_DIR,
    PREPROCESSOR_FILENAME,
    logger,
)


def run_pipeline():
    """Execute the complete training pipeline."""
    import joblib

    from src.data_ingestion import load_dataset, profile_dataset
    from src.data_processing import prepare_data
    from src.explainability import generate_explanation_report
    from src.feature_engineering import engineer_features
    from src.model_evaluation import (
        generate_comparison_table,
        plot_confusion_matrix,
        plot_roc_curves,
        print_classification_report,
    )
    from src.model_training import save_model, select_best_model, train_models

    print("\n" + "█" * 60)
    print("  CUSTOMER CHURN PREDICTION — TRAINING PIPELINE")
    print("█" * 60 + "\n")

    # ── Step 1: Generate dataset if not exists ────────────────────────
    if not DATASET_PATH.exists():
        logger.info("Dataset not found. Generating synthetic dataset...")
        from scripts.generate_dataset import main as generate_main
        generate_main()

    # ── Step 2: Load & profile data ───────────────────────────────────
    logger.info("\n▸ Step 1: Data Ingestion")
    df = load_dataset()
    profile = profile_dataset(df)

    # ── Step 3: Feature engineering ───────────────────────────────────
    logger.info("\n▸ Step 2: Feature Engineering")
    df = engineer_features(df)

    # ── Step 4: Data processing ───────────────────────────────────────
    logger.info("\n▸ Step 3: Data Processing")
    X_train, X_test, y_train, y_test, preprocessor, feature_names = prepare_data(df)

    # Save preprocessor and feature names
    joblib.dump(preprocessor, MODELS_DIR / PREPROCESSOR_FILENAME)
    joblib.dump(feature_names, MODELS_DIR / FEATURE_NAMES_FILENAME)
    logger.info(f"Preprocessor saved: {MODELS_DIR / PREPROCESSOR_FILENAME}")
    logger.info(f"Feature names saved: {MODELS_DIR / FEATURE_NAMES_FILENAME}")

    # ── Step 5: Model training ────────────────────────────────────────
    logger.info("\n▸ Step 4: Model Training")
    results = train_models(X_train, y_train, X_test, y_test, feature_names)

    # ── Step 6: Evaluation ────────────────────────────────────────────
    logger.info("\n▸ Step 5: Model Evaluation")

    # Comparison table
    metrics_only = {name: metrics for name, (_, metrics) in results.items()}
    generate_comparison_table(metrics_only)

    # Confusion matrices & classification reports
    for name, (model, metrics) in results.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        print_classification_report(y_test, y_pred, name)
        plot_confusion_matrix(
            y_test, y_pred, name,
            save_path=str(MODELS_DIR / f"confusion_matrix_{name}.png")
        )

    # ROC curves
    roc_data = {}
    for name, (model, _) in results.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        roc_data[name] = (y_test, y_prob)
    plot_roc_curves(roc_data, save_path=str(MODELS_DIR / "roc_curves.png"))

    # ── Step 7: Select & save best model ──────────────────────────────
    logger.info("\n▸ Step 6: Model Selection")
    best_name, best_model, best_metrics = select_best_model(results)
    save_model(best_model)

    # Save best model metadata
    metadata = {
        "best_model": best_name,
        "metrics": best_metrics,
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "all_model_metrics": metrics_only,
    }
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    logger.info(f"Model metadata saved: {MODELS_DIR / 'model_metadata.json'}")

    # ── Step 8: Explainability ────────────────────────────────────────
    logger.info("\n▸ Step 7: Explainability (SHAP)")
    explanation = generate_explanation_report(
        best_model, X_test, feature_names, best_name,
        output_dir=str(MODELS_DIR)
    )

    # ── Summary ───────────────────────────────────────────────────────
    print("\n" + "█" * 60)
    print("  PIPELINE COMPLETE — SUMMARY")
    print("█" * 60)
    print(f"\n  Best Model        : {best_name}")
    print(f"  Accuracy          : {best_metrics['accuracy']:.4f}")
    print(f"  Precision         : {best_metrics['precision']:.4f}")
    print(f"  Recall            : {best_metrics['recall']:.4f}")
    print(f"  F1 Score          : {best_metrics['f1_score']:.4f}")
    print(f"  ROC AUC           : {best_metrics['roc_auc']:.4f}")
    print(f"  Features          : {len(feature_names)}")
    print(f"\n  Artifacts saved to: {MODELS_DIR}")
    print("█" * 60 + "\n")


if __name__ == "__main__":
    run_pipeline()
