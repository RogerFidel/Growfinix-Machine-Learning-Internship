"""Model training, hyperparameter tuning, cross-validation, and artifact serialization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from config import (
    DEFAULT_MODEL_PATH,
    DEFAULT_RAW_DATA_PATH,
    MODELS_DIR,
    PROCESSED_TRAIN_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_loader import load_dataset
from src.preprocessing import (
    build_preprocessor,
    clean_dataset,
    split_features_target,
    split_train_test,
)

LOGISTIC_REGRESSION_MODEL_PATH: Path = MODELS_DIR / "logistic_regression_model.pkl"
SVM_MODEL_PATH: Path = MODELS_DIR / "svm_model.pkl"

MODEL_ARTIFACT_PATHS: dict[str, Path] = {
    "logistic_regression": LOGISTIC_REGRESSION_MODEL_PATH,
    "svm": SVM_MODEL_PATH,
}


@dataclass
class TrainingResult:
    """Summary returned after training and validating a candidate model."""

    model_name: str
    estimator: Any
    cv_scores: dict[str, float]
    artifact_path: Path | None = None
    best_params: dict[str, Any] = field(default_factory=dict)


def get_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Return candidate classification estimators configured for HeartGuard AI.

    Args:
        random_state: Seed for deterministic model initialization.

    Returns:
        Mapping of model identifier to unfitted estimator instance.
    """
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            random_state=random_state,
        ),
        "svm": SVC(
            probability=True,
            random_state=random_state,
        ),
    }


def get_param_grids() -> dict[str, dict[str, list[Any]]]:
    """Return hyperparameter search grids for Pipeline(`preprocessor`, `classifier`)."""
    return {
        "logistic_regression": {
            "classifier__C": [0.01, 0.1, 1.0, 10.0],
            "classifier__solver": ["lbfgs", "liblinear"],
            "classifier__class_weight": [None, "balanced"],
        },
        "svm": {
            "classifier__C": [0.1, 1.0, 10.0],
            "classifier__kernel": ["rbf", "linear"],
            "classifier__gamma": ["scale", "auto"],
            "classifier__class_weight": [None, "balanced"],
        },
    }


def load_processed_training_data(
    train_path: Path | str = PROCESSED_TRAIN_PATH,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load the saved processed training dataset produced in Phase 3.

    Args:
        train_path: Path to `heart_train_processed.csv`.

    Returns:
        Tuple of (processed training features DataFrame, binary target Series).

    Raises:
        FileNotFoundError: If the processed training dataset does not exist.
    """
    path = Path(train_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Processed training dataset not found at '{path}'. "
            "Run Phase 3 preprocessing first."
        )

    df = pd.read_csv(path)
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"Target column '{TARGET_COLUMN}' not found in '{path}'.")

    X_proc = df.drop(columns=[TARGET_COLUMN])
    y_proc = df[TARGET_COLUMN].astype(int)
    return X_proc, y_proc


def train_model(
    model_name: str,
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: Any | None = None,
    param_grid: dict[str, list[Any]] | None = None,
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> TrainingResult:
    """Fit a classification pipeline on training data with cross-validation & tuning.

    When `preprocessor` is provided, an unfitted `ColumnTransformer` is wrapped
    inside a scikit-learn `Pipeline` alongside `estimator` so that every CV fold
    fits imputation, encoding, and scaling strictly on its own training fold,
    preventing any validation/test data leakage.

    Args:
        model_name: Human-readable identifier for the model.
        estimator: Unfitted scikit-learn compatible classifier.
        X_train: Training feature matrix.
        y_train: Training target vector.
        preprocessor: Optional unfitted preprocessing transformer.
        param_grid: Optional GridSearchCV hyperparameter grid.
        cv_splits: Number of stratified cross-validation folds.
        random_state: Seed for reproducible CV fold shuffling.

    Returns:
        TrainingResult containing the fitted pipeline, CV scores, and best params.
    """
    if preprocessor is not None:
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", estimator),
            ]
        )
    else:
        pipeline = Pipeline(steps=[("classifier", estimator)])

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    scoring = {
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
        "f1": "f1",
    }

    if param_grid:
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring=scoring,
            refit="roc_auc",
            cv=cv,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best_idx = int(search.best_index_)
        cv_results = search.cv_results_
        cv_scores = {
            "cv_roc_auc_mean": round(float(cv_results["mean_test_roc_auc"][best_idx]), 4),
            "cv_roc_auc_std": round(float(cv_results["std_test_roc_auc"][best_idx]), 4),
            "cv_accuracy_mean": round(float(cv_results["mean_test_accuracy"][best_idx]), 4),
            "cv_accuracy_std": round(float(cv_results["std_test_accuracy"][best_idx]), 4),
            "cv_f1_mean": round(float(cv_results["mean_test_f1"][best_idx]), 4),
            "cv_f1_std": round(float(cv_results["std_test_f1"][best_idx]), 4),
        }
        return TrainingResult(
            model_name=model_name,
            estimator=search.best_estimator_,
            cv_scores=cv_scores,
            best_params=dict(search.best_params_),
        )

    scores = cross_validate(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )
    pipeline.fit(X_train, y_train)
    cv_scores = {
        "cv_roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
        "cv_roc_auc_std": round(float(np.std(scores["test_roc_auc"])), 4),
        "cv_accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
        "cv_accuracy_std": round(float(np.std(scores["test_accuracy"])), 4),
        "cv_f1_mean": round(float(np.mean(scores["test_f1"])), 4),
        "cv_f1_std": round(float(np.std(scores["test_f1"])), 4),
    }
    return TrainingResult(
        model_name=model_name,
        estimator=pipeline,
        cv_scores=cv_scores,
        best_params={},
    )


def save_artifact(artifact: Any, output_path: Path | str = DEFAULT_MODEL_PATH) -> Path:
    """Persist a trained pipeline or preprocessing object using Joblib.

    Args:
        artifact: Serializable scikit-learn Pipeline or model object.
        output_path: Destination `.pkl` or `.joblib` file path.

    Returns:
        Resolved Path to the saved artifact.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_path)
    return out_path.resolve()


def train_and_save_models(
    raw_path: Path | str = DEFAULT_RAW_DATA_PATH,
    processed_train_path: Path | str = PROCESSED_TRAIN_PATH,
    artifact_paths: dict[str, Path] | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, TrainingResult]:
    """Train Logistic Regression and SVM pipelines and persist them via Joblib.

    Loads the Phase 3 processed training dataset to verify training partition
    consistency, then fits full `Pipeline(preprocessor, classifier)` models via
    5-fold Stratified CV GridSearchCV on the unscaled training split so that each
    saved `.pkl` file bundles a complete preprocessing pipeline + tuned model
    with zero cross-validation leakage.
    """
    X_proc_train, y_proc_train = load_processed_training_data(processed_train_path)
    print(
        f"[HeartGuard AI] Loaded processed training dataset: "
        f"{X_proc_train.shape[0]} rows x {X_proc_train.shape[1]} features "
        f"(positive rate: {y_proc_train.mean():.4f})"
    )

    raw_df = load_dataset(raw_path)
    cleaned_df = clean_dataset(raw_df, drop_duplicates=True)
    X_all, y_all = split_features_target(cleaned_df, target_column=TARGET_COLUMN)
    splits = split_train_test(
        X_all, y_all, test_size=TEST_SIZE, random_state=random_state
    )

    if not np.array_equal(splits.y_train.to_numpy(), y_proc_train.to_numpy()):
        raise ValueError(
            "Training targets from raw split do not align with processed training CSV."
        )

    candidates = get_candidate_models(random_state=random_state)
    param_grids = get_param_grids()
    target_paths = artifact_paths or MODEL_ARTIFACT_PATHS

    results: dict[str, TrainingResult] = {}
    for model_key, estimator in candidates.items():
        print(f"\n[Training] Starting 5-fold Stratified GridSearchCV for '{model_key}'...")
        result = train_model(
            model_name=model_key,
            estimator=estimator,
            X_train=splits.X_train,
            y_train=splits.y_train,
            preprocessor=build_preprocessor(),
            param_grid=param_grids.get(model_key),
            cv_splits=5,
            random_state=random_state,
        )
        saved_path = save_artifact(result.estimator, target_paths[model_key])
        result.artifact_path = saved_path
        results[model_key] = result

        print(f"[Trained]  Model: {model_key}")
        print(f"           Pipeline steps: {list(result.estimator.named_steps.keys())}")
        print(f"           Best params:    {result.best_params}")
        print(
            f"           5-Fold CV:      "
            f"ROC-AUC={result.cv_scores['cv_roc_auc_mean']:.4f} (+/- {result.cv_scores['cv_roc_auc_std']:.4f}), "
            f"Accuracy={result.cv_scores['cv_accuracy_mean']:.4f}, "
            f"F1={result.cv_scores['cv_f1_mean']:.4f}"
        )
        print(f"           Saved to:       {saved_path}")

    return results


if __name__ == "__main__":
    train_and_save_models()
