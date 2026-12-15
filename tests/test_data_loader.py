"""Tests for HeartGuard AI dataset loading, inspection, and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data_loader import (
    get_feature_documentation,
    inspect_dataset,
    load_dataset,
    summarize_target,
)


def test_load_and_inspect_genuine_cleveland_dataset() -> None:
    """Genuine UCI Cleveland dataset loads with 303 rows, 14 cols, 6 missing cells."""
    df = load_dataset()
    summary = inspect_dataset(df)

    assert summary.rows == 303
    assert summary.columns == 14
    assert summary.duplicate_rows == 0
    assert summary.missing_counts["ca"] == 4
    assert summary.missing_counts["thal"] == 2
    assert sum(summary.missing_counts.values()) == 6


def test_load_dataset_missing_file_raises_clear_error(tmp_path: Path) -> None:
    """Missing dataset path raises FileNotFoundError with download guidance."""
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_dataset(tmp_path / "nonexistent.csv")


def test_feature_documentation_and_target_summary() -> None:
    """Feature dictionary covers all 14 attributes and target summary matches counts."""
    doc_df = get_feature_documentation()
    assert len(doc_df) == 14
    assert list(doc_df.columns) == ["feature", "kind", "description"]

    df = load_dataset()
    target_info = summarize_target(df, target_column="num")
    assert target_info["raw_counts"] == {0: 164, 1: 55, 2: 36, 3: 35, 4: 13}
    assert target_info["binary_counts"] == {"absence_0": 164, "presence_1_to_4": 139}
    assert target_info["disease_prevalence"] == 0.4587
