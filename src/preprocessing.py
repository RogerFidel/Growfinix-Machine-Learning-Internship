"""Data cleaning, outlier inspection, splitting, and leakage-free preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    DEFAULT_PREPROCESSOR_PATH,
    DEFAULT_RAW_DATA_PATH,
    NUMERIC_FEATURES,
    PROCESSED_TEST_PATH,
    PROCESSED_TRAIN_PATH,
    RANDOM_STATE,
    RAW_TARGET_COLUMN,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_loader import load_dataset


@dataclass
class SplitData:
    """Container for train/test feature and target partitions."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


@dataclass
class PreprocessingArtifacts:
    """Outputs produced by the end-to-end leakage-free preprocessing pipeline."""

    cleaned_df: pd.DataFrame
    split_data: SplitData
    preprocessor: ColumnTransformer
    X_train_processed: pd.DataFrame
    X_test_processed: pd.DataFrame
    outlier_report: pd.DataFrame
    duplicate_count: int
    saved_paths: dict[str, Path]


def inspect_outliers(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    iqr_multiplier: float = 1.5,
) -> pd.DataFrame:
    """Inspect numeric distributions for IQR-based outliers without mutating records.

    Clinical outliers (e.g., elevated cholesterol or blood pressure) often reflect
    genuine high-risk patients rather than recording errors, so this function only
    quantifies and reports them instead of silently removing records.

    Args:
        df: Input DataFrame.
        columns: Numeric columns to inspect. Defaults to continuous clinical features.
        iqr_multiplier: Fence multiplier applied to the interquartile range.

    Returns:
        DataFrame summarizing bounds, outlier counts, and percentages per feature.
    """
    target_cols = columns or ["age", "trestbps", "chol", "thalach", "oldpeak"]
    rows: list[dict[str, Any]] = []

    for col in target_cols:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        outlier_mask = (series < lower) | (series > upper)
        outlier_count = int(outlier_mask.sum())
        outlier_pct = round((outlier_count / len(series)) * 100, 2) if len(series) else 0.0

        rows.append(
            {
                "feature": col,
                "q1": round(q1, 3),
                "q3": round(q3, 3),
                "iqr": round(iqr, 3),
                "lower_bound": round(lower, 3),
                "upper_bound": round(upper, 3),
                "min_val": round(float(series.min()), 3),
                "max_val": round(float(series.max()), 3),
                "outlier_count": outlier_count,
                "outlier_pct": outlier_pct,
            }
        )

    return pd.DataFrame(rows)


def convert_target_to_binary(
    df: pd.DataFrame,
    raw_target_col: str = RAW_TARGET_COLUMN,
    binary_target_col: str = TARGET_COLUMN,
    drop_raw_target: bool = True,
) -> pd.DataFrame:
    """Convert multi-class angiographic diagnosis (`num` 0..4) into binary target.

    Mapping:
        - `0` -> `0` (Absence of heart disease, <50% diameter narrowing)
        - `1, 2, 3, 4` -> `1` (Presence of heart disease, >50% diameter narrowing)

    Args:
        df: Input DataFrame containing `raw_target_col`.
        raw_target_col: Source multi-class target column name.
        binary_target_col: Destination binary target column name.
        drop_raw_target: Whether to drop `raw_target_col` after conversion.

    Returns:
        Copy of DataFrame with binary target column.
    """
    result = df.copy()
    if raw_target_col not in result.columns:
        raise KeyError(f"Raw target column '{raw_target_col}' not found in DataFrame.")
    if result[raw_target_col].isna().any():
        raise ValueError(f"Target column '{raw_target_col}' contains missing values.")

    result[binary_target_col] = (result[raw_target_col] > 0).astype(int)
    if drop_raw_target and raw_target_col != binary_target_col:
        result = result.drop(columns=[raw_target_col])
    return result


def clean_dataset(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Clean raw clinical records prior to train/test splitting.

    Performs strictly leakage-free record-level operations:
    - Coerces columns to numeric dtype while preserving `NaN` for imputation on train split.
    - Removes exact duplicate rows if present.
    - Converts UCI Cleveland `num` (0..4) into binary `target` (0/1) if present.

    Args:
        df: Raw input DataFrame.
        drop_duplicates: Whether to drop exact duplicate rows.

    Returns:
        Cleaned DataFrame ready for feature/target separation and splitting.
    """
    cleaned = df.copy()
    for col in cleaned.columns:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if drop_duplicates:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    if RAW_TARGET_COLUMN in cleaned.columns and TARGET_COLUMN not in cleaned.columns:
        cleaned = convert_target_to_binary(
            cleaned,
            raw_target_col=RAW_TARGET_COLUMN,
            binary_target_col=TARGET_COLUMN,
            drop_raw_target=True,
        )

    return cleaned


def split_features_target(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate independent predictor features (X) from binary dependent target (y).

    Args:
        df: Cleaned DataFrame containing `target_column`.
        target_column: Name of the binary target variable column.

    Returns:
        Tuple of (features DataFrame, integer target Series).
    """
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in DataFrame.")

    X = df.drop(columns=[target_column]).copy()
    y = df[target_column].astype(int).copy()
    return X, y


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> SplitData:
    """Perform stratified train/test splitting to preserve class proportions.

    Args:
        X: Predictor feature matrix.
        y: Binary target vector.
        test_size: Proportion of records allocated to the test split.
        random_state: Random seed for reproducible splitting.

    Returns:
        SplitData container holding training and testing partitions.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return SplitData(
        X_train=X_train.copy(),
        X_test=X_test.copy(),
        y_train=y_train.copy(),
        y_test=y_test.copy(),
    )


def build_preprocessor(
    numeric_features: list[str] = NUMERIC_FEATURES,
    categorical_features: list[str] = CATEGORICAL_FEATURES,
    binary_features: list[str] | None = BINARY_FEATURES,
) -> ColumnTransformer:
    """Construct an unfitted scikit-learn ColumnTransformer for clinical features.

    Pipeline design:
    - Numeric features: median imputation (robust to clinical skew) + StandardScaler.
    - Binary features: most-frequent imputation (preserves 0/1 clinical indicators).
    - Nominal categorical features: most-frequent imputation + OneHotEncoder
      (`handle_unknown="ignore"`, dense output).

    Args:
        numeric_features: Continuous/discrete numeric feature names.
        categorical_features: Multi-class nominal categorical feature names.
        binary_features: Optional 0/1 binary feature names.

    Returns:
        Unfitted scikit-learn ColumnTransformer instance.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    transformers: list[tuple[str, Pipeline, list[str]]] = [
        ("numeric", numeric_pipeline, list(numeric_features)),
    ]

    if binary_features:
        binary_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
            ]
        )
        transformers.append(("binary", binary_pipeline, list(binary_features)))

    transformers.append(
        ("categorical", categorical_pipeline, list(categorical_features))
    )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def fit_transform_splits(
    split_data: SplitData,
    preprocessor: ColumnTransformer | None = None,
) -> tuple[ColumnTransformer, pd.DataFrame, pd.DataFrame]:
    """Fit preprocessor strictly on training data and transform train/test splits.

    Args:
        split_data: SplitData object from `split_train_test`.
        preprocessor: Optional unfitted ColumnTransformer. Built from schema defaults if None.

    Returns:
        Tuple of (fitted_preprocessor, X_train_processed, X_test_processed).
    """
    transformer = preprocessor if preprocessor is not None else build_preprocessor()

    # Fit strictly on training partition to prevent data leakage
    transformer.fit(split_data.X_train)

    feature_names = list(transformer.get_feature_names_out())
    X_train_arr = transformer.transform(split_data.X_train)
    X_test_arr = transformer.transform(split_data.X_test)

    X_train_processed = pd.DataFrame(
        X_train_arr,
        columns=feature_names,
        index=split_data.X_train.index,
    )
    X_test_processed = pd.DataFrame(
        X_test_arr,
        columns=feature_names,
        index=split_data.X_test.index,
    )
    return transformer, X_train_processed, X_test_processed


def save_processed_splits(
    X_train_processed: pd.DataFrame,
    X_test_processed: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    train_path: Path | str = PROCESSED_TRAIN_PATH,
    test_path: Path | str = PROCESSED_TEST_PATH,
    preprocessor: ColumnTransformer | None = None,
    preprocessor_path: Path | str = DEFAULT_PREPROCESSOR_PATH,
) -> dict[str, Path]:
    """Save leakage-free processed train/test splits and optional preprocessor artifact.

    Args:
        X_train_processed: Transformed training features.
        X_test_processed: Transformed test features.
        y_train: Training binary target Series.
        y_test: Test binary target Series.
        train_path: Output CSV path for processed training split.
        test_path: Output CSV path for processed test split.
        preprocessor: Optional fitted ColumnTransformer to serialize.
        preprocessor_path: Output joblib path for fitted preprocessor.

    Returns:
        Dictionary mapping artifact keys to saved file paths.
    """
    saved: dict[str, Path] = {}

    train_out = Path(train_path)
    test_out = Path(test_path)
    train_out.parent.mkdir(parents=True, exist_ok=True)
    test_out.parent.mkdir(parents=True, exist_ok=True)

    train_df = X_train_processed.copy()
    train_df[TARGET_COLUMN] = y_train
    train_df.to_csv(train_out, index=False)
    saved["train_processed"] = train_out

    test_df = X_test_processed.copy()
    test_df[TARGET_COLUMN] = y_test
    test_df.to_csv(test_out, index=False)
    saved["test_processed"] = test_out

    if preprocessor is not None:
        prep_out = Path(preprocessor_path)
        prep_out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(preprocessor, prep_out)
        saved["preprocessor"] = prep_out

    return saved


def run_preprocessing_pipeline(
    raw_path: Path | str = DEFAULT_RAW_DATA_PATH,
    save_outputs: bool = True,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> PreprocessingArtifacts:
    """Execute the complete Phase 3 preprocessing workflow end-to-end.

    Args:
        raw_path: Path to the raw dataset.
        save_outputs: Whether to persist processed splits and fitted preprocessor.
        test_size: Fraction of records reserved for testing.
        random_state: Seed for reproducible splitting.

    Returns:
        PreprocessingArtifacts containing cleaned data, splits, fitted pipeline,
        outlier report, duplicate count, and saved file paths.
    """
    raw_df = load_dataset(raw_path)
    duplicate_count = int(raw_df.duplicated().sum())
    outlier_report = inspect_outliers(raw_df)

    cleaned_df = clean_dataset(raw_df, drop_duplicates=True)
    X, y = split_features_target(cleaned_df, target_column=TARGET_COLUMN)
    split_data = split_train_test(X, y, test_size=test_size, random_state=random_state)

    fitted_preprocessor, X_train_proc, X_test_proc = fit_transform_splits(split_data)

    saved_paths: dict[str, Path] = {}
    if save_outputs:
        saved_paths = save_processed_splits(
            X_train_processed=X_train_proc,
            X_test_processed=X_test_proc,
            y_train=split_data.y_train,
            y_test=split_data.y_test,
            preprocessor=fitted_preprocessor,
        )

    return PreprocessingArtifacts(
        cleaned_df=cleaned_df,
        split_data=split_data,
        preprocessor=fitted_preprocessor,
        X_train_processed=X_train_proc,
        X_test_processed=X_test_proc,
        outlier_report=outlier_report,
        duplicate_count=duplicate_count,
        saved_paths=saved_paths,
    )
