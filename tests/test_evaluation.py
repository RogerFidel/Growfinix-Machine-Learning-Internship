"""Tests for Phase 6 model evaluation, comparison, ROC/CM charts, and JSON export."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import numpy as np

from src.evaluation import (
    EvaluationMetrics,
    compare_models,
    evaluate_classifier,
    evaluate_saved_models,
    load_untouched_test_data,
    save_metrics,
)
from src.train import LOGISTIC_REGRESSION_MODEL_PATH, SVM_MODEL_PATH


def test_load_untouched_test_data_dimensions() -> None:
    """Untouched held-out test split has 61 rows and aligns with processed test CSV."""
    X_test, y_test = load_untouched_test_data()

    assert X_test.shape == (61, 13)
    assert len(y_test) == 61
    assert int((y_test == 0).sum()) == 33
    assert int((y_test == 1).sum()) == 28


def test_evaluate_saved_classifiers_and_compare(tmp_path: Path) -> None:
    """Both saved models evaluate cleanly and generate comparison table + artifacts."""
    X_test, y_test = load_untouched_test_data()
    lr_model = joblib.load(LOGISTIC_REGRESSION_MODEL_PATH)
    svm_model = joblib.load(SVM_MODEL_PATH)

    lr_metrics = evaluate_classifier(lr_model, X_test, y_test)
    svm_metrics = evaluate_classifier(svm_model, X_test, y_test)

    for metrics in (lr_metrics, svm_metrics):
        assert isinstance(metrics, EvaluationMetrics)
        assert 0.0 <= metrics.accuracy <= 1.0
        assert 0.0 <= metrics.precision <= 1.0
        assert 0.0 <= metrics.recall <= 1.0
        assert 0.0 <= metrics.f1_score <= 1.0
        assert 0.0 <= metrics.roc_auc <= 1.0
        assert metrics.confusion_matrix.shape == (2, 2)
        assert int(np.sum(metrics.confusion_matrix)) == len(y_test)
        assert len(metrics.fpr) == len(metrics.tpr)
        assert "No Disease (0)" in metrics.classification_report_text

    comp_df = compare_models(
        [
            ("Logistic Regression", lr_metrics),
            ("Support Vector Machine (SVM)", svm_metrics),
        ]
    )
    assert list(comp_df["model"]) == [
        "Logistic Regression",
        "Support Vector Machine (SVM)",
    ]

    metrics_file = save_metrics(
        {"Logistic Regression": lr_metrics, "SVM": svm_metrics},
        output_path=tmp_path / "metrics.json",
    )
    assert metrics_file.exists()
    loaded_json = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert set(loaded_json.keys()) == {"Logistic Regression", "SVM"}


def test_evaluate_saved_models_generates_charts_and_metrics(tmp_path: Path) -> None:
    """End-to-end evaluation writes confusion matrices, comparison, ROC, and JSON."""
    evaluated, comp_df, chart_paths = evaluate_saved_models(
        charts_dir=tmp_path / "charts",
        metrics_path=tmp_path / "metrics.json",
    )

    assert len(evaluated) == 2
    assert len(comp_df) == 2
    for key in (
        "lr_confusion_matrix",
        "svm_confusion_matrix",
        "model_comparison",
        "roc_curve_comparison",
        "metrics_json",
    ):
        assert key in chart_paths
        assert chart_paths[key].exists()
        assert chart_paths[key].stat().st_size > 0
