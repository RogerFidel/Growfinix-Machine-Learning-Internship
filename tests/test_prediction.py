"""Tests for HeartGuard AI inference, validation, and missing-artifact handling."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.prediction import (
    DEFAULT_PATIENT_PROFILE,
    PredictionResult,
    explain_linear_contributions,
    load_artifact,
    load_saved_models,
    predict_batch,
    predict_single,
    validate_patient_input,
)


def test_validate_patient_input_accepts_valid_profile() -> None:
    """Valid clinical profile passes validation and returns float dict."""
    validated = validate_patient_input(DEFAULT_PATIENT_PROFILE)

    assert len(validated) == 13
    assert validated["age"] == 54.0
    assert validated["thal"] == 3.0


@pytest.mark.parametrize(
    "bad_override",
    [
        {"age": 5},          # below min bound 18
        {"chol": 900},       # above max bound 700
        {"thal": 5},         # invalid discrete category
        {"cp": 9},           # invalid chest pain category
        {"trestbps": "abc"}, # non-numeric
        {"oldpeak": float("nan")},
    ],
)
def test_validate_patient_input_rejects_invalid_values(bad_override: dict) -> None:
    """Out-of-range, non-numeric, NaN, or invalid discrete values raise ValueError."""
    payload = dict(DEFAULT_PATIENT_PROFILE)
    payload.update(bad_override)

    with pytest.raises(ValueError, match="Invalid patient input"):
        validate_patient_input(payload)


def test_load_saved_models_handles_missing_files_gracefully(tmp_path: Path) -> None:
    """Missing model artifacts produce error messages instead of unhandled crashes."""
    missing_paths = {
        "logistic_regression": tmp_path / "missing_lr.pkl",
        "svm": tmp_path / "missing_svm.pkl",
    }
    loaded, errors = load_saved_models(missing_paths)

    assert loaded == {}
    assert set(errors.keys()) == {"logistic_regression", "svm"}

    with pytest.raises(FileNotFoundError):
        load_artifact(tmp_path / "missing_lr.pkl")


def test_predict_single_batch_and_explanations_on_saved_models() -> None:
    """Both saved models score single and batch records and LR explains contributions."""
    loaded, errors = load_saved_models()
    assert errors == {}
    assert set(loaded.keys()) == {"logistic_regression", "svm"}

    for model in loaded.values():
        res = predict_single(model, DEFAULT_PATIENT_PROFILE)
        assert isinstance(res, PredictionResult)
        assert res.predicted_label in {0, 1}
        assert res.probability_supported is True
        assert res.risk_probability is not None
        assert 0.0 <= res.risk_probability <= 1.0
        assert res.risk_tier in {"Low", "Moderate", "Elevated"}

    batch_df = pd.DataFrame([DEFAULT_PATIENT_PROFILE, DEFAULT_PATIENT_PROFILE])
    scored = predict_batch(loaded["logistic_regression"], batch_df)
    assert len(scored) == 2
    assert {"predicted_label", "risk_probability", "risk_tier"}.issubset(scored.columns)

    contribs = explain_linear_contributions(
        loaded["logistic_regression"], DEFAULT_PATIENT_PROFILE, top_n=6
    )
    assert len(contribs) == 6
    assert all("feature" in item and "contribution" in item for item in contribs)
