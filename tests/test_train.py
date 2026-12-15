"""Tests for Phase 5 model training, pipeline bundling, and Joblib serialization."""

from __future__ import annotations

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from config import TARGET_COLUMN
from src.data_loader import load_dataset
from src.preprocessing import (
    build_preprocessor,
    clean_dataset,
    split_features_target,
    split_train_test,
)
from src.train import (
    LOGISTIC_REGRESSION_MODEL_PATH,
    SVM_MODEL_PATH,
    get_candidate_models,
    load_processed_training_data,
    train_model,
)


def test_processed_training_dataset_loads_cleanly() -> None:
    """Saved processed training dataset loads with expected shape and no missing values."""
    X_proc, y_proc = load_processed_training_data()

    assert X_proc.shape == (242, 22)
    assert len(y_proc) == 242
    assert int(X_proc.isna().sum().sum()) == 0
    assert set(y_proc.unique()) == {0, 1}


def test_saved_models_load_with_complete_preprocessing_pipelines() -> None:
    """Both saved .pkl models load via joblib and include preprocessor + classifier."""
    assert LOGISTIC_REGRESSION_MODEL_PATH.exists()
    assert SVM_MODEL_PATH.exists()

    lr_pipeline = joblib.load(LOGISTIC_REGRESSION_MODEL_PATH)
    svm_pipeline = joblib.load(SVM_MODEL_PATH)

    for pipeline, expected_cls in (
        (lr_pipeline, LogisticRegression),
        (svm_pipeline, SVC),
    ):
        assert isinstance(pipeline, Pipeline)
        assert "preprocessor" in pipeline.named_steps
        assert "classifier" in pipeline.named_steps
        assert isinstance(pipeline.named_steps["preprocessor"], ColumnTransformer)
        assert isinstance(pipeline.named_steps["classifier"], expected_cls)


def test_loaded_models_predict_on_raw_records_including_missing_values() -> None:
    """Loaded pipelines accept raw clinical inputs (including NaNs) for inference."""
    raw_df = load_dataset()
    cleaned_df = clean_dataset(raw_df)
    X_raw, _ = split_features_target(cleaned_df, target_column=TARGET_COLUMN)

    # Include row index 302 (which has missing `ca`) to verify end-to-end imputation
    sample_inputs = X_raw.iloc[[0, 1, 302]]

    for model_path in (LOGISTIC_REGRESSION_MODEL_PATH, SVM_MODEL_PATH):
        model = joblib.load(model_path)
        preds = model.predict(sample_inputs)
        probs = model.predict_proba(sample_inputs)

        assert preds.shape == (3,)
        assert set(np.unique(preds)).issubset({0, 1})
        assert probs.shape == (3, 2)
        assert np.allclose(probs.sum(axis=1), 1.0)
        assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_training_reproducibility_with_fixed_random_state() -> None:
    """Repeated training runs with identical random_state yield identical CV scores."""
    cleaned = clean_dataset(load_dataset())
    X, y = split_features_target(cleaned, target_column=TARGET_COLUMN)
    splits = split_train_test(X, y)

    candidates_1 = get_candidate_models(random_state=42)
    candidates_2 = get_candidate_models(random_state=42)

    res_1 = train_model(
        "logistic_regression",
        candidates_1["logistic_regression"],
        splits.X_train,
        splits.y_train,
        preprocessor=build_preprocessor(),
        random_state=42,
    )
    res_2 = train_model(
        "logistic_regression",
        candidates_2["logistic_regression"],
        splits.X_train,
        splits.y_train,
        preprocessor=build_preprocessor(),
        random_state=42,
    )

    assert res_1.cv_scores == res_2.cv_scores
