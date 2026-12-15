"""Centralized project configuration for HeartGuard AI."""

from pathlib import Path

# Project Root & Core Directories
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = BASE_DIR / "models"
NOTEBOOKS_DIR: Path = BASE_DIR / "notebooks"
SRC_DIR: Path = BASE_DIR / "src"
ASSETS_DIR: Path = BASE_DIR / "assets"
SCREENSHOTS_DIR: Path = BASE_DIR / "screenshots"
TESTS_DIR: Path = BASE_DIR / "tests"

# Default Artifact Paths
DEFAULT_RAW_DATA_PATH: Path = RAW_DATA_DIR / "processed.cleveland.data"
DEFAULT_PROCESSED_DATA_PATH: Path = PROCESSED_DATA_DIR / "heart_processed.csv"
PROCESSED_TRAIN_PATH: Path = PROCESSED_DATA_DIR / "heart_train_processed.csv"
PROCESSED_TEST_PATH: Path = PROCESSED_DATA_DIR / "heart_test_processed.csv"
DEFAULT_MODEL_PATH: Path = MODELS_DIR / "heart_disease_model.joblib"
DEFAULT_PREPROCESSOR_PATH: Path = MODELS_DIR / "preprocessor.joblib"
DEFAULT_METRICS_PATH: Path = MODELS_DIR / "metrics.json"

# Dataset Feature Schema (UCI Cleveland Heart Disease)
RAW_TARGET_COLUMN: str = "num"
NUMERIC_FEATURES: list[str] = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
    "ca",
]
BINARY_FEATURES: list[str] = [
    "sex",
    "fbs",
    "exang",
]
CATEGORICAL_FEATURES: list[str] = [
    "cp",
    "restecg",
    "slope",
    "thal",
]
ALL_FEATURES: list[str] = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# Modeling & Reproducibility Defaults
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
TARGET_COLUMN: str = "target"
DEFAULT_DECISION_THRESHOLD: float = 0.5

# Application Metadata
APP_TITLE: str = "HeartGuard AI"
APP_SUBTITLE: str = "Heart Disease Risk Prediction & Clinical Decision Support"
APP_LAYOUT: str = "wide"


def ensure_directories() -> None:
    """Create required project directories if they do not already exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        NOTEBOOKS_DIR,
        ASSETS_DIR,
        SCREENSHOTS_DIR,
        TESTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
