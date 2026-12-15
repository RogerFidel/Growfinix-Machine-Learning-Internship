"""Inference utilities, input validation, and model explanation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import ALL_FEATURES, DEFAULT_DECISION_THRESHOLD, DEFAULT_MODEL_PATH
from src.train import MODEL_ARTIFACT_PATHS

NUMERIC_BOUNDS: dict[str, tuple[float, float, str]] = {
    "age": (18.0, 110.0, "Age (years)"),
    "trestbps": (70.0, 260.0, "Resting Blood Pressure (mm Hg)"),
    "chol": (80.0, 700.0, "Serum Cholesterol (mg/dl)"),
    "thalach": (50.0, 240.0, "Maximum Heart Rate (bpm)"),
    "oldpeak": (0.0, 10.0, "ST Depression (oldpeak)"),
}

ALLOWED_DISCRETE_VALUES: dict[str, tuple[set[int], str]] = {
    "sex": ({0, 1}, "Sex (0 = Female, 1 = Male)"),
    "cp": ({1, 2, 3, 4}, "Chest Pain Type (1-4)"),
    "fbs": ({0, 1}, "Fasting Blood Sugar > 120 mg/dl (0/1)"),
    "restecg": ({0, 1, 2}, "Resting ECG (0-2)"),
    "exang": ({0, 1}, "Exercise-Induced Angina (0/1)"),
    "slope": ({1, 2, 3}, "Peak Exercise ST Slope (1-3)"),
    "ca": ({0, 1, 2, 3}, "Major Vessels Colored by Fluoroscopy (0-3)"),
    "thal": ({3, 6, 7}, "Thalassemia Stress Result (3, 6, 7)"),
}

DEFAULT_PATIENT_PROFILE: dict[str, float] = {
    "age": 54.0,
    "sex": 1.0,
    "cp": 3.0,
    "trestbps": 130.0,
    "chol": 240.0,
    "fbs": 0.0,
    "restecg": 0.0,
    "thalach": 150.0,
    "exang": 0.0,
    "oldpeak": 1.0,
    "slope": 2.0,
    "ca": 0.0,
    "thal": 3.0,
}


@dataclass(frozen=True)
class PredictionResult:
    """Structured heart disease risk prediction for a single patient record."""

    predicted_label: int
    risk_probability: float | None
    risk_tier: str
    probability_supported: bool = True


def load_artifact(artifact_path: Path | str = DEFAULT_MODEL_PATH) -> Any:
    """Load a persisted model or preprocessing pipeline from disk.

    Args:
        artifact_path: Path to the serialized Joblib artifact.

    Returns:
        Deserialized model or Pipeline object.

    Raises:
        FileNotFoundError: If the model artifact file does not exist.
    """
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at '{path}'. Run `python -m src.train` first."
        )
    return joblib.load(path)


def load_saved_models(
    model_paths: dict[str, Path] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Gracefully load all configured trained model pipelines.

    Returns:
        Tuple of `(loaded_models, errors_by_key)`.
    """
    paths = model_paths or MODEL_ARTIFACT_PATHS
    loaded: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for key, path in paths.items():
        try:
            loaded[key] = load_artifact(path)
        except Exception as exc:  # noqa: BLE001
            errors[key] = str(exc)

    return loaded, errors


def validate_patient_input(input_features: dict[str, Any]) -> dict[str, float]:
    """Validate and coerce all 13 clinical features for inference.

    Args:
        input_features: Mapping of feature names to user-supplied values.

    Returns:
        Sanitized float dictionary ordered consistently for `ALL_FEATURES`.

    Raises:
        ValueError: If required fields are missing, non-numeric, or out of range.
    """
    issues: list[str] = []
    sanitized: dict[str, float] = {}

    for feature in ALL_FEATURES:
        if feature not in input_features or input_features[feature] is None:
            issues.append(f"Missing required field '{feature}'.")
            continue

        raw_val = input_features[feature]
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            issues.append(f"Field '{feature}' must be numeric (got {raw_val!r}).")
            continue

        if not np.isfinite(val):
            issues.append(f"Field '{feature}' must be a finite number.")
            continue

        if feature in NUMERIC_BOUNDS:
            low, high, label = NUMERIC_BOUNDS[feature]
            if not (low <= val <= high):
                issues.append(f"{label} must be between {low} and {high} (got {val}).")
                continue

        if feature in ALLOWED_DISCRETE_VALUES:
            allowed, label = ALLOWED_DISCRETE_VALUES[feature]
            if not val.is_integer() or int(val) not in allowed:
                issues.append(
                    f"{label} must be one of {sorted(allowed)} (got {raw_val!r})."
                )
                continue
            val = float(int(val))

        sanitized[feature] = val

    if issues:
        raise ValueError("Invalid patient input: " + " ".join(issues))

    return sanitized


def classify_risk_tier(probability: float | None, predicted_label: int) -> str:
    """Map predicted probability (or label fallback) to an educational risk tier."""
    if probability is None:
        return "Elevated" if predicted_label == 1 else "Low"
    if probability < 0.35:
        return "Low"
    if probability < 0.65:
        return "Moderate"
    return "Elevated"


def predict_single(
    model: Any,
    input_features: dict[str, Any],
    threshold: float = DEFAULT_DECISION_THRESHOLD,
) -> PredictionResult:
    """Run heart disease risk prediction for a single validated patient record.

    Args:
        model: Fitted scikit-learn Pipeline or classifier.
        input_features: Mapping of the 13 clinical feature names to values.
        threshold: Probability cutoff for positive classification.

    Returns:
        PredictionResult with label, probability (if supported), and risk tier.
    """
    validated = validate_patient_input(input_features)
    row_df = pd.DataFrame([validated], columns=ALL_FEATURES)

    prob_supported = hasattr(model, "predict_proba")
    probability: float | None = None
    if prob_supported:
        probability = round(float(model.predict_proba(row_df)[0, 1]), 4)

    if prob_supported and not np.isclose(threshold, DEFAULT_DECISION_THRESHOLD):
        label = int(probability is not None and probability >= threshold)
    else:
        label = int(model.predict(row_df)[0])

    tier = classify_risk_tier(probability, label)
    return PredictionResult(
        predicted_label=label,
        risk_probability=probability,
        risk_tier=tier,
        probability_supported=prob_supported,
    )


def predict_batch(
    model: Any,
    input_df: pd.DataFrame,
    threshold: float = DEFAULT_DECISION_THRESHOLD,
) -> pd.DataFrame:
    """Run heart disease risk predictions across a batch DataFrame."""
    missing_cols = [col for col in ALL_FEATURES if col not in input_df.columns]
    if missing_cols:
        raise ValueError(f"Input DataFrame missing required columns: {missing_cols}")

    features_df = input_df[ALL_FEATURES].copy()
    result_df = input_df.copy()

    prob_supported = hasattr(model, "predict_proba")
    if prob_supported:
        probs = np.asarray(model.predict_proba(features_df)[:, 1], dtype=float)
        result_df["risk_probability"] = np.round(probs, 4)
        if not np.isclose(threshold, DEFAULT_DECISION_THRESHOLD):
            preds = (probs >= threshold).astype(int)
        else:
            preds = np.asarray(model.predict(features_df), dtype=int)
    else:
        probs = None
        preds = np.asarray(model.predict(features_df), dtype=int)
        result_df["risk_probability"] = np.nan

    result_df["predicted_label"] = preds
    result_df["risk_tier"] = [
        classify_risk_tier(
            float(probs[i]) if probs is not None else None,
            int(preds[i]),
        )
        for i in range(len(preds))
    ]
    return result_df


def explain_linear_contributions(
    model_pipeline: Any,
    input_features: dict[str, Any],
    top_n: int = 6,
) -> list[dict[str, Any]]:
    """Compute per-feature linear log-odds contributions for an input record.

    Uses the fitted preprocessor and linear classifier coefficients (`coef_`)
    strictly from the trained model—only active/non-zero features are ranked.
    """
    if not hasattr(model_pipeline, "named_steps"):
        return []
    preprocessor = model_pipeline.named_steps.get("preprocessor")
    classifier = model_pipeline.named_steps.get("classifier")
    if preprocessor is None or classifier is None or not hasattr(classifier, "coef_"):
        return []

    validated = validate_patient_input(input_features)
    row_df = pd.DataFrame([validated], columns=ALL_FEATURES)
    transformed = np.asarray(preprocessor.transform(row_df))[0]
    feature_names = list(preprocessor.get_feature_names_out())
    coefs = np.asarray(classifier.coef_[0], dtype=float)

    contributions: list[dict[str, Any]] = []
    for name, value, weight in zip(feature_names, transformed, coefs):
        if np.isclose(value, 0.0):
            continue
        effect = float(value * weight)
        contributions.append(
            {
                "feature": name,
                "transformed_value": round(float(value), 3),
                "weight": round(float(weight), 4),
                "contribution": round(effect, 4),
                "direction": "Increases risk score" if effect > 0 else "Decreases risk score",
            }
        )

    contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return contributions[:top_n]
