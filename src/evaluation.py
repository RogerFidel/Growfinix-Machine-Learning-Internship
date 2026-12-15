"""Model evaluation, benchmark comparison, diagnostic charting, and metric export."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

from config import (
    DEFAULT_DECISION_THRESHOLD,
    DEFAULT_METRICS_PATH,
    DEFAULT_RAW_DATA_PATH,
    PROCESSED_TEST_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_loader import load_dataset
from src.preprocessing import (
    clean_dataset,
    split_features_target,
    split_train_test,
)
from src.train import MODEL_ARTIFACT_PATHS
from src.visualization import (
    EDA_CHARTS_DIR,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_roc_comparison,
)


@dataclass(frozen=True)
class EvaluationMetrics:
    """Standard binary classification metrics for clinical risk modeling."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    confusion_matrix: np.ndarray
    fpr: np.ndarray = field(default_factory=lambda: np.array([]))
    tpr: np.ndarray = field(default_factory=lambda: np.array([]))
    classification_report_text: str = ""
    classification_report_dict: dict[str, Any] = field(default_factory=dict)


def load_untouched_test_data(
    raw_path: Path | str = DEFAULT_RAW_DATA_PATH,
    processed_test_path: Path | str = PROCESSED_TEST_PATH,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load the untouched held-out test split and verify target alignment.

    Returns raw test predictors (`X_test`) for complete end-to-end Pipeline
    evaluation alongside the binary ground-truth labels (`y_test`), asserting
    exact consistency with Phase 3's saved `heart_test_processed.csv`.
    """
    proc_path = Path(processed_test_path)
    if not proc_path.exists():
        raise FileNotFoundError(
            f"Processed test dataset not found at '{proc_path}'. "
            "Run Phase 3 preprocessing first."
        )
    proc_test_df = pd.read_csv(proc_path)
    y_proc_test = proc_test_df[TARGET_COLUMN].astype(int)

    raw_df = load_dataset(raw_path)
    cleaned_df = clean_dataset(raw_df, drop_duplicates=True)
    X_all, y_all = split_features_target(cleaned_df, target_column=TARGET_COLUMN)
    splits = split_train_test(
        X_all, y_all, test_size=TEST_SIZE, random_state=random_state
    )

    if not np.array_equal(splits.y_test.to_numpy(), y_proc_test.to_numpy()):
        raise ValueError(
            "Test targets from raw split do not match saved processed test CSV."
        )

    return splits.X_test, splits.y_test


def _get_positive_scores(model: Any, X_test: pd.DataFrame) -> np.ndarray:
    """Extract continuous positive-class probabilities or decision scores."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X_test)[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        raw_scores = np.asarray(model.decision_function(X_test), dtype=float)
        return 1.0 / (1.0 + np.exp(-raw_scores))
    return np.asarray(model.predict(X_test), dtype=float)


def evaluate_classifier(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = DEFAULT_DECISION_THRESHOLD,
) -> EvaluationMetrics:
    """Evaluate a fitted classifier against a held-out test partition.

    Args:
        model: Fitted classifier or Pipeline supporting `predict_proba` / `predict`.
        X_test: Untouched test feature matrix.
        y_test: True binary test labels.
        threshold: Probability threshold for positive-class assignment.

    Returns:
        EvaluationMetrics summary object with metrics, ROC curve, and report.
    """
    y_true = np.asarray(y_test, dtype=int)
    y_scores = _get_positive_scores(model, X_test)

    if np.isclose(threshold, DEFAULT_DECISION_THRESHOLD):
        y_pred = np.asarray(model.predict(X_test), dtype=int)
    else:
        y_pred = (y_scores >= threshold).astype(int)

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    cm = confusion_matrix(y_true, y_pred)
    target_names = ["No Disease (0)", "Heart Disease (1)"]
    report_text = classification_report(
        y_true, y_pred, target_names=target_names, digits=4
    )
    report_dict = classification_report(
        y_true, y_pred, target_names=target_names, output_dict=True
    )

    return EvaluationMetrics(
        accuracy=round(float(accuracy_score(y_true, y_pred)), 4),
        precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        f1_score=round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        roc_auc=round(float(roc_auc_score(y_true, y_scores)), 4),
        confusion_matrix=cm,
        fpr=fpr,
        tpr=tpr,
        classification_report_text=report_text,
        classification_report_dict=report_dict,
    )


def compare_models(results: list[tuple[str, EvaluationMetrics]]) -> pd.DataFrame:
    """Aggregate evaluation metrics across candidate models into a sorted table.

    Args:
        results: List of `(model_name, EvaluationMetrics)` tuples.

    Returns:
        Comparison DataFrame sorted by `roc_auc` then `f1_score` descending.
    """
    rows = [
        {
            "model": name,
            "accuracy": metrics.accuracy,
            "precision": metrics.precision,
            "recall": metrics.recall,
            "f1_score": metrics.f1_score,
            "roc_auc": metrics.roc_auc,
            "tn": int(metrics.confusion_matrix[0, 0]),
            "fp": int(metrics.confusion_matrix[0, 1]),
            "fn": int(metrics.confusion_matrix[1, 0]),
            "tp": int(metrics.confusion_matrix[1, 1]),
        }
        for name, metrics in results
    ]
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            by=["roc_auc", "f1_score"], ascending=[False, False]
        ).reset_index(drop=True)
    return df


def _serialize_metrics(metrics: EvaluationMetrics) -> dict[str, Any]:
    """Convert EvaluationMetrics into a JSON-serializable dictionary."""
    return {
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1_score": metrics.f1_score,
        "roc_auc": metrics.roc_auc,
        "confusion_matrix": metrics.confusion_matrix.tolist(),
        "classification_report": metrics.classification_report_dict,
    }


def save_metrics(
    metrics: EvaluationMetrics | dict[str, EvaluationMetrics],
    output_path: Path | str = DEFAULT_METRICS_PATH,
) -> Path:
    """Persist evaluation metrics to disk as JSON for reporting and UI display.

    Args:
        metrics: Single EvaluationMetrics or mapping of model name to EvaluationMetrics.
        output_path: Destination JSON file path.

    Returns:
        Resolved Path to the saved metrics file.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(metrics, dict):
        payload = {name: _serialize_metrics(m) for name, m in metrics.items()}
    else:
        payload = _serialize_metrics(metrics)

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path.resolve()


def evaluate_saved_models(
    model_paths: dict[str, Path] | None = None,
    charts_dir: Path | str = EDA_CHARTS_DIR,
    metrics_path: Path | str = DEFAULT_METRICS_PATH,
) -> tuple[dict[str, EvaluationMetrics], pd.DataFrame, dict[str, Path]]:
    """Evaluate saved Logistic Regression and SVM models on the untouched test set."""
    paths = model_paths or MODEL_ARTIFACT_PATHS
    X_test, y_test = load_untouched_test_data()

    display_names = {
        "logistic_regression": "Logistic Regression",
        "svm": "Support Vector Machine (SVM)",
    }

    evaluated: dict[str, EvaluationMetrics] = {}
    chart_paths: dict[str, Path] = {}
    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for key, model_file in paths.items():
        if not Path(model_file).exists():
            raise FileNotFoundError(
                f"Model artifact '{model_file}' not found. Run Phase 5 training first."
            )
        model = joblib.load(model_file)
        label = display_names.get(key, key)
        metrics = evaluate_classifier(model, X_test, y_test)
        evaluated[label] = metrics

        print(f"\n=== {label} (Untouched Test Set: n={len(y_test)}) ===")
        print(metrics.classification_report_text)
        print("Confusion Matrix [[TN, FP], [FN, TP]]:")
        print(metrics.confusion_matrix)

    comparison_df = compare_models(list(evaluated.items()))
    print("\n=== Model Comparison Summary ===")
    print(comparison_df.to_string(index=False))

    # Save confusion matrices
    cm_filenames = {
        "Logistic Regression": ("lr_confusion_matrix", "14_lr_confusion_matrix.png"),
        "Support Vector Machine (SVM)": ("svm_confusion_matrix", "15_svm_confusion_matrix.png"),
    }
    for label, metrics in evaluated.items():
        chart_key, filename = cm_filenames.get(
            label,
            (
                f"{label.lower().replace(' ', '_')}_cm",
                f"{label.lower().replace(' ', '_')}_confusion_matrix.png",
            ),
        )
        cm_path = out_dir / filename
        fig = plot_confusion_matrix(
            metrics.confusion_matrix,
            title=f"{label} — Test Confusion Matrix (n={len(y_test)})",
            save_path=cm_path,
        )
        plt.close(fig)
        chart_paths[chart_key] = cm_path

    # Save model comparison bar chart
    comp_path = out_dir / "16_model_comparison.png"
    fig_comp = plot_model_comparison(comparison_df, save_path=comp_path)
    plt.close(fig_comp)
    chart_paths["model_comparison"] = comp_path

    # Save overlaid ROC curve comparison
    roc_path = out_dir / "17_roc_curve_comparison.png"
    roc_inputs = [
        (label, m.fpr, m.tpr, m.roc_auc) for label, m in evaluated.items()
    ]
    fig_roc = plot_roc_comparison(roc_inputs, save_path=roc_path)
    plt.close(fig_roc)
    chart_paths["roc_curve_comparison"] = roc_path

    saved_metrics_file = save_metrics(evaluated, output_path=metrics_path)
    chart_paths["metrics_json"] = saved_metrics_file

    return evaluated, comparison_df, chart_paths


if __name__ == "__main__":
    evaluate_saved_models()
