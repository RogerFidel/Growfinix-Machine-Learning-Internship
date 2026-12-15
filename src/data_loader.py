"""Dataset loading, source documentation, and inspection utilities for HeartGuard AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from config import RAW_DATA_DIR

UCI_HEART_DISEASE_REPO_URL: str = (
    "https://archive.ics.uci.edu/dataset/45/heart+disease"
)
UCI_CLEVELAND_DATA_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
    "processed.cleveland.data"
)
UCI_HEART_DISEASE_NAMES_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
    "heart-disease.names"
)

CLEVELAND_RAW_DATA_PATH: Path = RAW_DATA_DIR / "processed.cleveland.data"
CLEVELAND_NAMES_PATH: Path = RAW_DATA_DIR / "heart-disease.names"

CLEVELAND_COLUMNS: list[str] = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

FEATURE_METADATA: dict[str, dict[str, str]] = {
    "age": {
        "kind": "Continuous",
        "description": "Age of the patient in years.",
    },
    "sex": {
        "kind": "Binary categorical",
        "description": "Biological sex (1 = male, 0 = female).",
    },
    "cp": {
        "kind": "Nominal categorical",
        "description": (
            "Chest pain type (1 = typical angina, 2 = atypical angina, "
            "3 = non-anginal pain, 4 = asymptomatic)."
        ),
    },
    "trestbps": {
        "kind": "Continuous",
        "description": "Resting blood pressure on hospital admission (mm Hg).",
    },
    "chol": {
        "kind": "Continuous",
        "description": "Serum cholesterol concentration (mg/dl).",
    },
    "fbs": {
        "kind": "Binary categorical",
        "description": "Fasting blood sugar > 120 mg/dl (1 = true, 0 = false).",
    },
    "restecg": {
        "kind": "Nominal categorical",
        "description": (
            "Resting electrocardiographic results (0 = normal, "
            "1 = ST-T wave abnormality, 2 = probable/definite left ventricular hypertrophy)."
        ),
    },
    "thalach": {
        "kind": "Continuous",
        "description": "Maximum heart rate achieved during exercise testing (bpm).",
    },
    "exang": {
        "kind": "Binary categorical",
        "description": "Exercise-induced angina (1 = yes, 0 = no).",
    },
    "oldpeak": {
        "kind": "Continuous",
        "description": "ST depression induced by exercise relative to rest.",
    },
    "slope": {
        "kind": "Ordinal categorical",
        "description": (
            "Slope of peak exercise ST segment "
            "(1 = upsloping, 2 = flat, 3 = downsloping)."
        ),
    },
    "ca": {
        "kind": "Discrete / ordinal",
        "description": "Number of major vessels (0-3) colored by fluoroscopy.",
    },
    "thal": {
        "kind": "Nominal categorical",
        "description": (
            "Thallium stress test result "
            "(3 = normal, 6 = fixed defect, 7 = reversible defect)."
        ),
    },
    "num": {
        "kind": "Target (ordinal / binary)",
        "description": (
            "Angiographic heart disease diagnosis: 0 = <50% diameter narrowing "
            "(absence); 1-4 = >50% diameter narrowing (presence/severity)."
        ),
    },
}


@dataclass(frozen=True)
class DatasetSummary:
    """Structural summary of a loaded tabular dataset."""

    rows: int
    columns: int
    column_names: list[str]
    missing_counts: dict[str, int]
    dtypes: dict[str, str] = field(default_factory=dict)
    duplicate_rows: int = 0


def load_dataset(file_path: Path | str = CLEVELAND_RAW_DATA_PATH) -> pd.DataFrame:
    """Load the genuine raw dataset from disk without modifying or fabricating records.

    Supports both the headerless UCI `.data` format (`processed.cleveland.data`)
    and standard headered `.csv` files. Missing markers (`?`) are parsed as `NaN`.

    Args:
        file_path: Path to the raw dataset file.

    Returns:
        Raw dataset as a pandas DataFrame.

    Raises:
        FileNotFoundError: If the dataset file does not exist at `file_path`.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Download the genuine UCI Cleveland "
            f"dataset from {UCI_CLEVELAND_DATA_URL} into '{RAW_DATA_DIR}'."
        )

    if path.suffix.lower() == ".data" or path.name == "processed.cleveland.data":
        return pd.read_csv(
            path,
            header=None,
            names=CLEVELAND_COLUMNS,
            na_values="?",
        )

    return pd.read_csv(path, na_values="?")


def inspect_dataset(df: pd.DataFrame) -> DatasetSummary:
    """Inspect dimensions, column names, data types, missing values, and duplicates.

    Args:
        df: Input dataset DataFrame.

    Returns:
        DatasetSummary instance describing the dataset structure and data quality.
    """
    return DatasetSummary(
        rows=int(df.shape[0]),
        columns=int(df.shape[1]),
        column_names=list(df.columns),
        missing_counts={col: int(count) for col, count in df.isna().sum().items()},
        dtypes={col: str(dtype) for col, dtype in df.dtypes.items()},
        duplicate_rows=int(df.duplicated().sum()),
    )


def get_feature_documentation() -> pd.DataFrame:
    """Return a structured documentation table for all 14 UCI Cleveland attributes."""
    records = [
        {
            "feature": feature,
            "kind": meta["kind"],
            "description": meta["description"],
        }
        for feature, meta in FEATURE_METADATA.items()
    ]
    return pd.DataFrame(records)


def summarize_target(
    df: pd.DataFrame,
    target_column: str = "num",
) -> dict[str, Any]:
    """Summarize both raw multi-class (`0..4`) and binary target distributions.

    Args:
        df: Dataset DataFrame containing `target_column`.
        target_column: Name of the target column.

    Returns:
        Dictionary with raw grade counts, binary presence counts, and prevalence.

    Raises:
        KeyError: If `target_column` is not present in `df`.
    """
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in dataset.")

    raw_counts = {
        int(k): int(v)
        for k, v in df[target_column].value_counts().sort_index().items()
    }
    binary_series = (df[target_column] > 0).astype(int)
    binary_counts = {
        "absence_0": int((binary_series == 0).sum()),
        "presence_1_to_4": int((binary_series == 1).sum()),
    }
    total = len(df)
    prevalence = round(binary_counts["presence_1_to_4"] / total, 4) if total else 0.0

    return {
        "raw_counts": raw_counts,
        "binary_counts": binary_counts,
        "disease_prevalence": prevalence,
    }
