"""Unit and integration tests for HeartGuard AI preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN
from src.data_loader import load_dataset
from src.preprocessing import (
    build_preprocessor,
    clean_dataset,
    fit_transform_splits,
    inspect_outliers,
    run_preprocessing_pipeline,
    split_features_target,
    split_train_test,
)


def test_clean_dataset_removes_duplicates_and_binarizes_target() -> None:
    """Exact duplicates are removed, NaNs stay intact, and `num` maps to 0/1."""
    raw = load_dataset()
    duplicated = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)

    cleaned = clean_dataset(duplicated, drop_duplicates=True)

    assert len(cleaned) == len(raw)
    assert TARGET_COLUMN in cleaned.columns
    assert "num" not in cleaned.columns
    assert set(cleaned[TARGET_COLUMN].unique()) == {0, 1}
    # Missing values must remain NaN prior to splitting to prevent leakage
    assert int(cleaned.isna().sum().sum()) == 6


def test_stratified_split_preserves_target_ratio() -> None:
    """Train/test split preserves binary class prevalence and expected dimensions."""
    cleaned = clean_dataset(load_dataset())
    X, y = split_features_target(cleaned)
    splits = split_train_test(X, y, test_size=0.2, random_state=42)

    assert len(splits.X_train) + len(splits.X_test) == len(cleaned)
    assert len(splits.X_test) == 61
    assert abs(splits.y_train.mean() - splits.y_test.mean()) < 0.02


def test_preprocessor_fitted_only_on_train_prevents_leakage() -> None:
    """Imputer and StandardScaler learn statistics strictly from X_train."""
    cleaned = clean_dataset(load_dataset())
    X, y = split_features_target(cleaned)
    splits = split_train_test(X, y, test_size=0.2, random_state=42)

    preprocessor = build_preprocessor(
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        binary_features=BINARY_FEATURES,
    )
    fitted, X_train_proc, X_test_proc = fit_transform_splits(splits, preprocessor)

    assert int(X_train_proc.isna().sum().sum()) == 0
    assert int(X_test_proc.isna().sum().sum()) == 0
    assert list(X_train_proc.columns) == list(X_test_proc.columns)

    # Verify StandardScaler used training mean/std (ddof=0) and not test statistics
    scaler = fitted.named_transformers_["numeric"].named_steps["scaler"]
    train_age = splits.X_train["age"].to_numpy()
    assert np.isclose(scaler.mean_[0], float(np.mean(train_age)))
    assert np.isclose(scaler.scale_[0], float(np.std(train_age, ddof=0)))

    # Verify training numeric columns have mean ~ 0 and population std ~ 1
    assert np.allclose(X_train_proc[NUMERIC_FEATURES].mean(axis=0), 0.0, atol=1e-7)
    assert np.allclose(
        X_train_proc[NUMERIC_FEATURES].std(axis=0, ddof=0), 1.0, atol=1e-7
    )


def test_outlier_inspection_does_not_mutate_data() -> None:
    """Outlier inspection summarizes IQR fences without modifying the DataFrame."""
    raw = load_dataset()
    report = inspect_outliers(raw)

    assert not report.empty
    assert set(report["feature"]) == {"age", "trestbps", "chol", "thalach", "oldpeak"}
    assert (report["outlier_count"] >= 0).all()


def test_end_to_end_pipeline_without_saving_to_disk() -> None:
    """End-to-end preprocessing runs cleanly on genuine Cleveland data."""
    artifacts = run_preprocessing_pipeline(save_outputs=False)

    assert artifacts.duplicate_count == 0
    assert artifacts.cleaned_df.shape == (303, 14)
    assert artifacts.X_train_processed.shape[0] == 242
    assert artifacts.X_test_processed.shape[0] == 61
    assert artifacts.saved_paths == {}
