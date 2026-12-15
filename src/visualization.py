"""Exploratory data analysis and diagnostic visualization utilities for HeartGuard AI."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from config import ASSETS_DIR, RAW_TARGET_COLUMN, TARGET_COLUMN

if TYPE_CHECKING:
    from matplotlib.figure import Figure

EDA_CHARTS_DIR: Path = ASSETS_DIR / "charts"

BINARY_LABELS: dict[int, str] = {
    0: "No Disease (0)",
    1: "Heart Disease (1)",
}
BINARY_ORDER: list[str] = ["No Disease (0)", "Heart Disease (1)"]
BINARY_PALETTE: dict[str, str] = {
    "No Disease (0)": "#2b8cbe",
    "Heart Disease (1)": "#e34a33",
}

CHEST_PAIN_LABELS: dict[int, str] = {
    1: "Typical Angina (1)",
    2: "Atypical Angina (2)",
    3: "Non-Anginal Pain (3)",
    4: "Asymptomatic (4)",
}


def configure_plot_style() -> None:
    """Apply consistent, publication-grade Matplotlib and Seaborn typography."""
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        rc={
            "font.family": "sans-serif",
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
        },
    )


def _resolve_target_column(df: pd.DataFrame, target_column: str | None) -> str:
    """Resolve the active target column (`target` or `num`) present in `df`."""
    if target_column is not None:
        if target_column not in df.columns:
            raise KeyError(f"Target column '{target_column}' not found in DataFrame.")
        return target_column
    if TARGET_COLUMN in df.columns:
        return TARGET_COLUMN
    if RAW_TARGET_COLUMN in df.columns:
        return RAW_TARGET_COLUMN
    raise KeyError("Neither 'target' nor 'num' column was found in DataFrame.")


def _prepare_eda_dataframe(
    df: pd.DataFrame,
    target_column: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Return a non-mutating DataFrame copy with standardized binary diagnosis labels."""
    resolved_col = _resolve_target_column(df, target_column)
    prepared = df.copy()
    prepared["target_binary"] = (prepared[resolved_col] > 0).astype(int)
    prepared["diagnosis_label"] = prepared["target_binary"].map(BINARY_LABELS)
    return prepared, resolved_col


def _save_matplotlib_figure(fig: Figure, save_path: Path | str | None) -> None:
    """Save a Matplotlib figure at high DPI if `save_path` is provided."""
    if save_path is None:
        return
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")


def _save_plotly_figure(fig: go.Figure, save_path: Path | str | None) -> None:
    """Save an interactive Plotly figure to HTML if `save_path` is provided."""
    if save_path is None:
        return
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs="cdn")


def _plot_continuous_distribution(
    df: pd.DataFrame,
    column: str,
    title: str,
    xlabel: str,
    hist_color: str,
    bins: int = 20,
    reference_lines: list[tuple[float, str, str]] | None = None,
    save_path: Path | str | None = None,
) -> Figure:
    """Create a standardized two-panel distribution view (histogram+KDE and boxplot)."""
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in DataFrame.")

    configure_plot_style()
    series = df[column].dropna()
    mean_val = float(series.mean())
    median_val = float(series.median())

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 4.5),
        gridspec_kw={"width_ratios": [2.2, 1.0]},
    )

    sns.histplot(series, bins=bins, kde=True, color=hist_color, edgecolor="white", ax=axes[0])
    axes[0].axvline(
        mean_val,
        color="#d95f02",
        linestyle="--",
        linewidth=1.6,
        label=f"Mean: {mean_val:.1f}",
    )
    axes[0].axvline(
        median_val,
        color="#1b9e77",
        linestyle=":",
        linewidth=1.8,
        label=f"Median: {median_val:.1f}",
    )
    if reference_lines:
        for ref_val, ref_label, ref_color in reference_lines:
            axes[0].axvline(
                ref_val,
                color=ref_color,
                linestyle="-.",
                linewidth=1.4,
                label=ref_label,
            )

    axes[0].set_title(f"{title} — Distribution")
    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel("Patient Count")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=True)

    sns.boxplot(y=series, color=hist_color, width=0.45, ax=axes[1])
    axes[1].set_title(f"{title} — Spread & Outliers")
    axes[1].set_ylabel(xlabel)
    axes[1].set_xlabel("All Patients (n={})".format(len(series)))

    fig.tight_layout()
    _save_matplotlib_figure(fig, save_path)
    return fig


def _plot_target_vs_numeric(
    df: pd.DataFrame,
    feature_col: str,
    title: str,
    ylabel: str,
    target_column: str | None = None,
    save_path: Path | str | None = None,
) -> Figure:
    """Create a two-panel comparison of a numeric feature across diagnosis groups."""
    if feature_col not in df.columns:
        raise KeyError(f"Column '{feature_col}' not found in DataFrame.")

    configure_plot_style()
    eda_df, _ = _prepare_eda_dataframe(df, target_column)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    sns.violinplot(
        data=eda_df,
        x="diagnosis_label",
        y=feature_col,
        order=BINARY_ORDER,
        hue="diagnosis_label",
        palette=BINARY_PALETTE,
        legend=False,
        inner="box",
        cut=0,
        ax=axes[0],
    )
    axes[0].set_title(f"{title} (Violin & Quartiles)")
    axes[0].set_xlabel("Heart Disease Status")
    axes[0].set_ylabel(ylabel)

    sns.kdeplot(
        data=eda_df,
        x=feature_col,
        hue="diagnosis_label",
        hue_order=BINARY_ORDER,
        palette=BINARY_PALETTE,
        fill=True,
        common_norm=False,
        alpha=0.35,
        linewidth=1.8,
        ax=axes[1],
    )
    axes[1].set_title(f"{title} (Conditional Density)")
    axes[1].set_xlabel(ylabel)
    axes[1].set_ylabel("Density")
    axes[1].set_ylim(bottom=0)
    if axes[1].get_legend() is not None:
        axes[1].get_legend().set_title("Diagnosis")

    fig.tight_layout()
    _save_matplotlib_figure(fig, save_path)
    return fig


def plot_target_distribution(
    df: pd.DataFrame,
    target_column: str = RAW_TARGET_COLUMN,
    save_path: Path | str | None = None,
) -> Figure:
    """Plot heart disease diagnosis distribution (multi-grade and binary)."""
    configure_plot_style()
    eda_df, resolved_col = _prepare_eda_dataframe(df, target_column)
    has_multigrade = eda_df[resolved_col].nunique() > 2

    if has_multigrade:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        grade_order = sorted(eda_df[resolved_col].dropna().unique())
        sns.countplot(
            data=eda_df,
            x=resolved_col,
            order=grade_order,
            hue=resolved_col,
            palette="viridis",
            legend=False,
            ax=axes[0],
        )
        axes[0].set_title("Heart Disease Severity Grades (UCI Raw num)")
        axes[0].set_xlabel("Angiographic Narrowing Grade (0 = <50%, 1-4 = >50%)")
        axes[0].set_ylabel("Patient Count")
        axes[0].set_ylim(bottom=0)
        for patch in axes[0].patches:
            height = int(patch.get_height())
            axes[0].annotate(
                f"{height}",
                (patch.get_x() + patch.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=9.5,
            )
        binary_ax = axes[1]
    else:
        fig, binary_ax = plt.subplots(1, 1, figsize=(6.5, 4.6))

    sns.countplot(
        data=eda_df,
        x="diagnosis_label",
        order=BINARY_ORDER,
        hue="diagnosis_label",
        palette=BINARY_PALETTE,
        legend=False,
        ax=binary_ax,
    )
    binary_ax.set_title("Heart Disease Binary Class Balance")
    binary_ax.set_xlabel("Diagnosis Category")
    binary_ax.set_ylabel("Patient Count")
    binary_ax.set_ylim(bottom=0, top=max(eda_df["diagnosis_label"].value_counts()) * 1.15)
    for patch in binary_ax.patches:
        count = int(patch.get_height())
        pct = (count / len(eda_df)) * 100
        binary_ax.annotate(
            f"{count} ({pct:.1f}%)",
            (patch.get_x() + patch.get_width() / 2.0, count),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.tight_layout()
    _save_matplotlib_figure(fig, save_path)
    return fig


def plot_age_distribution(
    df: pd.DataFrame,
    save_path: Path | str | None = None,
) -> Figure:
    """Plot overall patient age distribution and spread."""
    return _plot_continuous_distribution(
        df=df,
        column="age",
        title="Patient Age",
        xlabel="Age (years)",
        hist_color="#2b8cbe",
        bins=16,
        save_path=save_path,
    )


def plot_cholesterol_analysis(
    df: pd.DataFrame,
    save_path: Path | str | None = None,
) -> Figure:
    """Plot serum cholesterol distribution with clinical reference thresholds."""
    return _plot_continuous_distribution(
        df=df,
        column="chol",
        title="Serum Cholesterol",
        xlabel="Serum Cholesterol (mg/dl)",
        hist_color="#756bb1",
        bins=22,
        reference_lines=[
            (200.0, "Desirable Limit (200 mg/dl)", "#2ca25f"),
            (240.0, "High Threshold (240 mg/dl)", "#de2d26"),
        ],
        save_path=save_path,
    )


def plot_blood_pressure_analysis(
    df: pd.DataFrame,
    save_path: Path | str | None = None,
) -> Figure:
    """Plot resting blood pressure distribution with clinical reference thresholds."""
    return _plot_continuous_distribution(
        df=df,
        column="trestbps",
        title="Resting Blood Pressure",
        xlabel="Resting Blood Pressure (mm Hg)",
        hist_color="#31a354",
        bins=18,
        reference_lines=[
            (120.0, "Normal Reference (120 mm Hg)", "#2b8cbe"),
            (140.0, "Stage 2 Hypertension (140 mm Hg)", "#de2d26"),
        ],
        save_path=save_path,
    )


def plot_max_heart_rate_analysis(
    df: pd.DataFrame,
    save_path: Path | str | None = None,
) -> Figure:
    """Plot maximum achieved heart rate (`thalach`) distribution and spread."""
    return _plot_continuous_distribution(
        df=df,
        column="thalach",
        title="Maximum Heart Rate Achieved",
        xlabel="Maximum Heart Rate (bpm)",
        hist_color="#e6550d",
        bins=20,
        save_path=save_path,
    )


def plot_chest_pain_distribution(
    df: pd.DataFrame,
    target_column: str | None = None,
    save_path: Path | str | None = None,
) -> Figure:
    """Plot chest pain type distribution overall and stratified by heart disease."""
    if "cp" not in df.columns:
        raise KeyError("Column 'cp' not found in DataFrame.")

    configure_plot_style()
    eda_df, _ = _prepare_eda_dataframe(df, target_column)
    eda_df["cp_label"] = eda_df["cp"].astype(int).map(CHEST_PAIN_LABELS)
    cp_order = [CHEST_PAIN_LABELS[k] for k in sorted(CHEST_PAIN_LABELS)]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    sns.countplot(
        data=eda_df,
        x="cp_label",
        order=cp_order,
        hue="cp_label",
        palette="Blues_d",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Chest Pain Type Frequency")
    axes[0].set_xlabel("Chest Pain Classification")
    axes[0].set_ylabel("Patient Count")
    axes[0].set_ylim(bottom=0)
    axes[0].tick_params(axis="x", rotation=18)
    for patch in axes[0].patches:
        height = int(patch.get_height())
        axes[0].annotate(
            f"{height}",
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=9.5,
        )

    sns.countplot(
        data=eda_df,
        x="cp_label",
        order=cp_order,
        hue="diagnosis_label",
        hue_order=BINARY_ORDER,
        palette=BINARY_PALETTE,
        ax=axes[1],
    )
    axes[1].set_title("Chest Pain Type by Heart Disease Diagnosis")
    axes[1].set_xlabel("Chest Pain Classification")
    axes[1].set_ylabel("Patient Count")
    axes[1].set_ylim(bottom=0)
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].legend(title="Diagnosis", frameon=True)

    fig.tight_layout()
    _save_matplotlib_figure(fig, save_path)
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame,
    save_path: Path | str | None = None,
) -> Figure:
    """Plot a symmetric, annotated Pearson correlation heatmap across numeric columns."""
    configure_plot_style()
    corr_df = df.copy()
    if RAW_TARGET_COLUMN in corr_df.columns and TARGET_COLUMN not in corr_df.columns:
        corr_df["target_binary"] = (corr_df[RAW_TARGET_COLUMN] > 0).astype(int)

    corr_matrix = corr_df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(11.5, 9))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title("Clinical Feature & Target Correlation Matrix (Lower Triangle)")
    fig.tight_layout()
    _save_matplotlib_figure(fig, save_path)
    return fig


def plot_feature_distributions(
    df: pd.DataFrame,
    features: list[str] | None = None,
    target_column: str | None = None,
    save_path: Path | str | None = None,
) -> Figure:
    """Plot stratified distributions across a grid of continuous clinical features."""
    configure_plot_style()
    eda_df, _ = _prepare_eda_dataframe(df, target_column)
    selected = features or ["age", "trestbps", "chol", "thalach", "oldpeak"]

    ncols = 3
    nrows = int(np.ceil(len(selected) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4.3 * nrows))
    axes_flat = np.atleast_1d(axes).flatten()

    for idx, col in enumerate(selected):
        sns.histplot(
            data=eda_df,
            x=col,
            hue="diagnosis_label",
            hue_order=BINARY_ORDER,
            palette=BINARY_PALETTE,
            kde=True,
            element="step",
            ax=axes_flat[idx],
        )
        axes_flat[idx].set_title(f"{col} by Diagnosis")
        axes_flat[idx].set_ylabel("Patient Count")
        axes_flat[idx].set_ylim(bottom=0)

    for idx in range(len(selected), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Continuous Clinical Feature Distributions by Diagnosis", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_matplotlib_figure(fig, save_path)
    return fig


def plot_feature_relationships(
    df: pd.DataFrame,
    target_column: str | None = None,
    save_path: Path | str | None = None,
) -> go.Figure:
    """Build an interactive Plotly scatter matrix of key continuous clinical features."""
    eda_df, _ = _prepare_eda_dataframe(df, target_column)
    dimensions = [
        col for col in ("age", "trestbps", "chol", "thalach", "oldpeak") if col in eda_df.columns
    ]

    fig = px.scatter_matrix(
        eda_df,
        dimensions=dimensions,
        color="diagnosis_label",
        color_discrete_map=BINARY_PALETTE,
        category_orders={"diagnosis_label": BINARY_ORDER},
        labels={
            "age": "Age (yrs)",
            "trestbps": "Rest BP (mm Hg)",
            "chol": "Cholesterol (mg/dl)",
            "thalach": "Max HR (bpm)",
            "oldpeak": "ST Depression",
            "diagnosis_label": "Diagnosis",
        },
        title="Multivariate Clinical Feature Relationships by Heart Disease Status",
        opacity=0.72,
    )
    fig.update_traces(diagonal_visible=False, marker={"size": 5})
    fig.update_layout(
        height=760,
        width=960,
        template="plotly_white",
        legend_title_text="Diagnosis",
        font={"family": "Arial, sans-serif", "size": 12},
    )
    _save_plotly_figure(fig, save_path)
    return fig


def plot_target_vs_age(
    df: pd.DataFrame,
    target_column: str | None = None,
    save_path: Path | str | None = None,
) -> Figure:
    """Compare patient age distributions between absence and presence of heart disease."""
    return _plot_target_vs_numeric(
        df=df,
        feature_col="age",
        title="Heart Disease Status vs. Age",
        ylabel="Age (years)",
        target_column=target_column,
        save_path=save_path,
    )


def plot_target_vs_cholesterol(
    df: pd.DataFrame,
    target_column: str | None = None,
    save_path: Path | str | None = None,
) -> Figure:
    """Compare serum cholesterol distributions across heart disease diagnosis groups."""
    return _plot_target_vs_numeric(
        df=df,
        feature_col="chol",
        title="Heart Disease Status vs. Serum Cholesterol",
        ylabel="Serum Cholesterol (mg/dl)",
        target_column=target_column,
        save_path=save_path,
    )


def plot_target_vs_max_heart_rate(
    df: pd.DataFrame,
    target_column: str | None = None,
    save_path: Path | str | None = None,
) -> Figure:
    """Compare maximum heart rate achieved across heart disease diagnosis groups."""
    return _plot_target_vs_numeric(
        df=df,
        feature_col="thalach",
        title="Heart Disease Status vs. Maximum Heart Rate",
        ylabel="Maximum Heart Rate Achieved (bpm)",
        target_column=target_column,
        save_path=save_path,
    )


def plot_interactive_age_vs_max_hr(
    df: pd.DataFrame,
    target_column: str | None = None,
    save_path: Path | str | None = None,
) -> go.Figure:
    """Interactive Plotly scatter comparing Age vs. Max Heart Rate with marginal boxplots."""
    eda_df, _ = _prepare_eda_dataframe(df, target_column)
    fig = px.scatter(
        eda_df,
        x="age",
        y="thalach",
        color="diagnosis_label",
        color_discrete_map=BINARY_PALETTE,
        category_orders={"diagnosis_label": BINARY_ORDER},
        marginal_x="box",
        marginal_y="box",
        hover_data=["sex", "cp", "trestbps", "chol", "oldpeak"],
        labels={
            "age": "Age (years)",
            "thalach": "Maximum Heart Rate Achieved (bpm)",
            "diagnosis_label": "Diagnosis",
        },
        title="Age vs. Maximum Heart Rate by Heart Disease Status (Interactive)",
        opacity=0.8,
    )
    fig.update_layout(
        template="plotly_white",
        legend_title_text="Diagnosis",
        font={"family": "Arial, sans-serif", "size": 12},
    )
    _save_plotly_figure(fig, save_path)
    return fig


def generate_all_eda_charts(
    df: pd.DataFrame,
    output_dir: Path | str = EDA_CHARTS_DIR,
) -> dict[str, Path]:
    """Generate and save all Phase 4 EDA visualizations into `output_dir`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved: dict[str, Path] = {}

    matplotlib_jobs: list[tuple[str, str, Any]] = [
        ("target_distribution", "01_heart_disease_distribution.png", lambda p: plot_target_distribution(df, save_path=p)),
        ("age_distribution", "02_age_distribution.png", lambda p: plot_age_distribution(df, save_path=p)),
        ("cholesterol_analysis", "03_cholesterol_analysis.png", lambda p: plot_cholesterol_analysis(df, save_path=p)),
        ("blood_pressure_analysis", "04_resting_bp_analysis.png", lambda p: plot_blood_pressure_analysis(df, save_path=p)),
        ("max_heart_rate_analysis", "05_max_heart_rate_analysis.png", lambda p: plot_max_heart_rate_analysis(df, save_path=p)),
        ("chest_pain_distribution", "06_chest_pain_distribution.png", lambda p: plot_chest_pain_distribution(df, save_path=p)),
        ("correlation_heatmap", "07_correlation_heatmap.png", lambda p: plot_correlation_heatmap(df, save_path=p)),
        ("feature_distributions", "08_feature_distributions.png", lambda p: plot_feature_distributions(df, save_path=p)),
        ("target_vs_age", "09_target_vs_age.png", lambda p: plot_target_vs_age(df, save_path=p)),
        ("target_vs_cholesterol", "10_target_vs_cholesterol.png", lambda p: plot_target_vs_cholesterol(df, save_path=p)),
        ("target_vs_max_heart_rate", "11_target_vs_max_heart_rate.png", lambda p: plot_target_vs_max_heart_rate(df, save_path=p)),
    ]

    for key, filename, builder in matplotlib_jobs:
        file_path = out_dir / filename
        fig = builder(file_path)
        plt.close(fig)
        saved[key] = file_path

    scatter_matrix_path = out_dir / "12_feature_relationships_interactive.html"
    plot_feature_relationships(df, save_path=scatter_matrix_path)
    saved["feature_relationships_html"] = scatter_matrix_path

    age_hr_path = out_dir / "13_age_vs_max_hr_interactive.html"
    plot_interactive_age_vs_max_hr(df, save_path=age_hr_path)
    saved["age_vs_max_hr_html"] = age_hr_path

    return saved


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: list[str] | None = None,
    title: str = "Confusion Matrix",
    save_path: Path | str | None = None,
) -> Figure:
    """Plot an annotated binary classification confusion matrix with counts and percentages."""
    configure_plot_style()
    display_labels = labels or ["No Disease (0)", "Heart Disease (1)"]
    cm_arr = np.asarray(cm, dtype=int)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    row_pct = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr, dtype=float), where=row_sums != 0) * 100.0

    annot = np.empty_like(cm_arr, dtype=object)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            annot[i, j] = f"{cm_arr[i, j]}\n({row_pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm_arr,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=0.8,
        linecolor="white",
        xticklabels=display_labels,
        yticklabels=display_labels,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    _save_matplotlib_figure(fig, save_path)
    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    model_name: str = "Classifier",
    save_path: Path | str | None = None,
) -> Figure:
    """Plot a single classifier's ROC curve with AUC score."""
    from sklearn.metrics import roc_auc_score, roc_curve

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auc_score = float(roc_auc_score(y_true, y_scores))
    return plot_roc_comparison([(model_name, fpr, tpr, auc_score)], save_path=save_path)


def plot_roc_comparison(
    roc_curves: list[tuple[str, np.ndarray, np.ndarray, float]],
    title: str = "ROC Curve Comparison (Held-Out Test Set)",
    save_path: Path | str | None = None,
) -> Figure:
    """Plot overlaid ROC curves for one or more evaluated classifiers."""
    configure_plot_style()
    palette = ["#2b8cbe", "#e34a33", "#2ca25f", "#756bb1"]

    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    for idx, (model_name, fpr, tpr, auc_score) in enumerate(roc_curves):
        color = palette[idx % len(palette)]
        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2.3,
            label=f"{model_name} (ROC-AUC = {auc_score:.4f})",
        )

    ax.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        linestyle="--",
        color="#636363",
        linewidth=1.3,
        label="Random Classifier (AUC = 0.5000)",
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_title(title)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    _save_matplotlib_figure(fig, save_path)
    return fig


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    title: str = "Model Evaluation Comparison (Held-Out Test Set)",
    save_path: Path | str | None = None,
) -> Figure:
    """Plot grouped bar chart comparing classification metrics across models."""
    configure_plot_style()
    metric_cols = [
        col
        for col in ("accuracy", "precision", "recall", "f1_score", "roc_auc")
        if col in comparison_df.columns
    ]
    metric_labels = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-Score",
        "roc_auc": "ROC-AUC",
    }

    melted = comparison_df.melt(
        id_vars="model",
        value_vars=metric_cols,
        var_name="metric",
        value_name="score",
    )
    melted["metric_label"] = melted["metric"].map(metric_labels)

    n_models = int(comparison_df["model"].nunique())
    bar_palette = ["#2b8cbe", "#e34a33", "#2ca25f", "#756bb1"][:n_models]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    sns.barplot(
        data=melted,
        x="metric_label",
        y="score",
        hue="model",
        palette=bar_palette,
        ax=ax,
    )
    ax.set_ylim(0.0, 1.12)
    ax.set_title(title, pad=28)
    ax.set_xlabel("Evaluation Metric")
    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.legend(
        title=None,
        frameon=True,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=n_models,
    )

    for patch in ax.patches:
        height = float(patch.get_height())
        if height > 0:
            ax.annotate(
                f"{height:.3f}",
                (patch.get_x() + patch.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.tight_layout()
    _save_matplotlib_figure(fig, save_path)
    return fig
