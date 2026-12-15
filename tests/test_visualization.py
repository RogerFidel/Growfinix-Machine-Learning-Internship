"""Tests for HeartGuard AI Phase 4 EDA visualization module."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from src.data_loader import load_dataset
from src.visualization import (
    generate_all_eda_charts,
    plot_age_distribution,
    plot_blood_pressure_analysis,
    plot_chest_pain_distribution,
    plot_cholesterol_analysis,
    plot_correlation_heatmap,
    plot_feature_distributions,
    plot_feature_relationships,
    plot_interactive_age_vs_max_hr,
    plot_max_heart_rate_analysis,
    plot_target_distribution,
    plot_target_vs_age,
    plot_target_vs_cholesterol,
    plot_target_vs_max_heart_rate,
)


def test_matplotlib_seaborn_eda_plots_render_cleanly() -> None:
    """All Matplotlib/Seaborn EDA functions return Figure objects without error."""
    df = load_dataset()
    builders = [
        lambda: plot_target_distribution(df),
        lambda: plot_age_distribution(df),
        lambda: plot_cholesterol_analysis(df),
        lambda: plot_blood_pressure_analysis(df),
        lambda: plot_max_heart_rate_analysis(df),
        lambda: plot_chest_pain_distribution(df),
        lambda: plot_correlation_heatmap(df),
        lambda: plot_feature_distributions(df),
        lambda: plot_target_vs_age(df),
        lambda: plot_target_vs_cholesterol(df),
        lambda: plot_target_vs_max_heart_rate(df),
    ]
    for build in builders:
        fig = build()
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


def test_plotly_eda_plots_render_cleanly() -> None:
    """Plotly interactive relationship charts return valid Figure objects."""
    df = load_dataset()
    fig_matrix = plot_feature_relationships(df)
    fig_scatter = plot_interactive_age_vs_max_hr(df)

    assert isinstance(fig_matrix, go.Figure)
    assert isinstance(fig_scatter, go.Figure)


def test_generate_all_eda_charts_saves_files(tmp_path: Path) -> None:
    """All 13 EDA chart assets (11 PNG + 2 interactive HTML) are written to disk."""
    df = load_dataset()
    saved = generate_all_eda_charts(df, output_dir=tmp_path)

    assert len(saved) == 13
    for path in saved.values():
        assert path.exists()
        assert path.stat().st_size > 0
