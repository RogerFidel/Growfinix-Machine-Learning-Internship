"""HeartGuard AI — Healthcare Analytics & Heart Disease Risk Prediction Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import (
    APP_LAYOUT,
    APP_SUBTITLE,
    APP_TITLE,
    ASSETS_DIR,
    DEFAULT_DECISION_THRESHOLD,
    DEFAULT_METRICS_PATH,
    DEFAULT_RAW_DATA_PATH,
)
from src.data_loader import (
    UCI_HEART_DISEASE_REPO_URL,
    get_feature_documentation,
    load_dataset,
    summarize_target,
)
from src.prediction import (
    ALLOWED_DISCRETE_VALUES,
    DEFAULT_PATIENT_PROFILE,
    NUMERIC_BOUNDS,
    PredictionResult,
    explain_linear_contributions,
    load_saved_models,
    predict_single,
    validate_patient_input,
)
from src.train import MODEL_ARTIFACT_PATHS
from src.visualization import (
    EDA_CHARTS_DIR,
    plot_interactive_age_vs_max_hr,
)

PAGES: list[str] = [
    "Home Dashboard",
    "Patient Information",
    "Prediction",
    "Model Performance",
    "About",
]

CP_OPTIONS: dict[int, str] = {
    1: "1 — Typical Angina",
    2: "2 — Atypical Angina",
    3: "3 — Non-Anginal Pain",
    4: "4 — Asymptomatic",
}
RESTECG_OPTIONS: dict[int, str] = {
    0: "0 — Normal",
    1: "1 — ST-T Wave Abnormality",
    2: "2 — Left Ventricular Hypertrophy",
}
SLOPE_OPTIONS: dict[int, str] = {
    1: "1 — Upsloping",
    2: "2 — Flat",
    3: "3 — Downsloping",
}
THAL_OPTIONS: dict[int, str] = {
    3: "3 — Normal",
    6: "6 — Fixed Defect",
    7: "7 — Reversible Defect",
}

LOW_RISK_EXAMPLE: dict[str, float] = {
    "age": 41.0,
    "sex": 0.0,
    "cp": 2.0,
    "trestbps": 120.0,
    "chol": 204.0,
    "fbs": 0.0,
    "restecg": 0.0,
    "thalach": 172.0,
    "exang": 0.0,
    "oldpeak": 0.2,
    "slope": 1.0,
    "ca": 0.0,
    "thal": 3.0,
}

ELEVATED_RISK_EXAMPLE: dict[str, float] = {
    "age": 63.0,
    "sex": 1.0,
    "cp": 4.0,
    "trestbps": 150.0,
    "chol": 274.0,
    "fbs": 0.0,
    "restecg": 2.0,
    "thalach": 118.0,
    "exang": 1.0,
    "oldpeak": 2.6,
    "slope": 2.0,
    "ca": 2.0,
    "thal": 7.0,
}


def inject_custom_css() -> None:
    """Apply clean healthcare-grade navy, white, teal, and cyan dashboard styles."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #FFFFFF;
            color: #0B1F3A;
        }
        [data-testid="stSidebar"] {
            background-color: #F4F8FB;
            border-right: 1px solid #E2E8F0;
        }
        .hg-hero {
            background: linear-gradient(135deg, #0B1F3A 0%, #10375C 60%, #0D9488 100%);
            color: #FFFFFF;
            padding: 1.75rem 2rem;
            border-radius: 14px;
            margin-bottom: 1.5rem;
            box-shadow: 0 6px 18px rgba(11, 31, 58, 0.12);
        }
        .hg-hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 2rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .hg-hero p {
            margin: 0;
            color: #E0F2FE;
            font-size: 1rem;
        }
        .hg-badge {
            display: inline-block;
            background: rgba(6, 182, 212, 0.22);
            border: 1px solid rgba(103, 232, 249, 0.55);
            color: #ECFEFF;
            padding: 0.2rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.65rem;
            letter-spacing: 0.03em;
        }
        .hg-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #0D9488;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            margin-bottom: 1rem;
        }
        .hg-card-navy {
            border-top-color: #0B1F3A;
        }
        .hg-card-cyan {
            border-top-color: #06B6D4;
        }
        .hg-kpi-label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .hg-kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #0B1F3A;
            line-height: 1.2;
        }
        .hg-kpi-sub {
            font-size: 0.82rem;
            color: #0D9488;
            margin-top: 0.25rem;
        }
        .hg-tech-pill {
            display: inline-block;
            background: #F0FDFA;
            color: #0F766E;
            border: 1px solid #99F6E4;
            border-radius: 8px;
            padding: 0.4rem 0.75rem;
            margin: 0.25rem 0.25rem 0.25rem 0;
            font-size: 0.86rem;
            font-weight: 600;
        }
        .hg-disclaimer {
            background: #F8FAFC;
            border-left: 4px solid #06B6D4;
            border-top: 1px solid #E2E8F0;
            border-right: 1px solid #E2E8F0;
            border-bottom: 1px solid #E2E8F0;
            padding: 0.9rem 1.1rem;
            border-radius: 8px;
            font-size: 0.9rem;
            color: #1E293B;
            margin-top: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_cached_models() -> tuple[dict[str, Any], dict[str, str]]:
    """Load pre-trained Joblib pipelines once per session without retraining."""
    return load_saved_models(MODEL_ARTIFACT_PATHS)


@st.cache_data
def get_cached_dataset() -> pd.DataFrame | None:
    """Load the raw UCI Cleveland dataset if available on disk."""
    try:
        return load_dataset(DEFAULT_RAW_DATA_PATH)
    except FileNotFoundError:
        return None


@st.cache_data
def get_cached_metrics() -> dict[str, Any] | None:
    """Load persisted held-out test metrics JSON if available."""
    path = Path(DEFAULT_METRICS_PATH)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _ensure_session_state() -> None:
    """Initialize required session state keys safely."""
    if "patient_profile" not in st.session_state:
        st.session_state["patient_profile"] = dict(DEFAULT_PATIENT_PROFILE)
    if "profile_validated" not in st.session_state:
        st.session_state["profile_validated"] = False
    if "nav_page" not in st.session_state:
        qp_page = st.query_params.get("page")
        if qp_page in PAGES:
            st.session_state["nav_page"] = qp_page


def _render_kpi_card(label: str, value: str, subtext: str, accent: str = "") -> None:
    """Render a styled metric card."""
    card_cls = f"hg-card {accent}".strip()
    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="hg-kpi-label">{label}</div>
            <div class="hg-kpi-value">{value}</div>
            <div class="hg-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_educational_disclaimer() -> None:
    """Render mandatory non-diagnostic educational disclaimer banner."""
    st.markdown(
        """
        <div class="hg-disclaimer">
            <strong>Educational Notice:</strong> HeartGuard AI is a machine learning research and
            academic internship prototype trained on historical UCI Cleveland data (n = 303).
            Outputs represent statistical risk signals only and <strong>must never be interpreted as
            a confirmed medical diagnosis</strong> or used to guide clinical care without a qualified
            healthcare professional.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_home_dashboard(
    models: dict[str, Any],
    metrics_data: dict[str, Any] | None,
    raw_df: pd.DataFrame | None,
) -> None:
    """Page 1: Home Dashboard with overview KPIs, dataset info, and tech stack."""
    st.markdown(
        f"""
        <div class="hg-hero">
            <div class="hg-badge">GROWFINIX INTERNSHIP • HEALTHCARE ML ANALYTICS</div>
            <h1>{APP_TITLE}</h1>
            <p>{APP_SUBTITLE} — Educational Decision-Support Dashboard</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    best_auc_text = "N/A"
    best_model_sub = "Run evaluation to populate"
    if metrics_data:
        best_name, best_vals = max(
            metrics_data.items(), key=lambda item: item[1].get("roc_auc", 0.0)
        )
        best_auc_text = f"{best_vals.get('roc_auc', 0.0):.4f}"
        best_model_sub = f"Best Held-Out Test ({best_name})"

    dataset_rows = f"{len(raw_df)}" if raw_df is not None else "303"
    dataset_sub = "UCI Cleveland Records" if raw_df is not None else "Expected UCI Cleveland"

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        _render_kpi_card("Dataset Cohort", dataset_rows, dataset_sub, "hg-card-navy")
    with col2:
        _render_kpi_card("Clinical Features", "13", "Numeric, Binary & Nominal", "")
    with col3:
        _render_kpi_card(
            "Loaded Models",
            f"{len(models)} / 2",
            "LogReg & SVM Pipelines",
            "hg-card-cyan",
        )
    with col4:
        _render_kpi_card("Test ROC-AUC", best_auc_text, best_model_sub, "hg-card-navy")

    left_col, right_col = st.columns([1.15, 1.0])

    with left_col:
        st.subheader("Dataset Information & Clinical Scope")
        st.write(
            "HeartGuard AI uses the **UCI Cleveland Heart Disease** dataset "
            "(Cleveland Clinic Foundation, Robert Detrano, M.D., Ph.D.). "
            "Each record captures 13 non-invasive and exercise-stress clinical attributes "
            "mapped to a binary angiographic heart disease indicator (`0`: <50% narrowing, "
            "`1`: >50% narrowing)."
        )
        if raw_df is not None:
            summary = summarize_target(raw_df, target_column="num")
            st.markdown(
                f"- **Dimensions:** `{raw_df.shape[0]}` patients × `{raw_df.shape[1]}` columns\n"
                f"- **Binary Class Balance:** `{summary['binary_counts']['absence_0']}` No Disease (`0`) vs. "
                f"`{summary['binary_counts']['presence_1_to_4']}` Heart Disease (`1–4`) "
                f"(`{summary['disease_prevalence'] * 100:.1f}%` prevalence)\n"
                f"- **Missing Values in Raw Data:** `6` total (`ca`: 4, `thal`: 2), imputed strictly inside training pipelines"
            )
            fig_hr = plot_interactive_age_vs_max_hr(raw_df)
            fig_hr.update_layout(height=390, margin={"t": 50, "b": 30, "l": 30, "r": 20})
            st.plotly_chart(fig_hr, width="stretch")
        else:
            st.warning(
                "Raw dataset file was not found in `data/raw/processed.cleveland.data`. "
                "Interactive cohort preview is unavailable."
            )

    with right_col:
        st.subheader("Technologies & Architecture")
        tech_items = [
            "Python 3.13",
            "Pandas",
            "NumPy",
            "Scikit-learn",
            "Joblib",
            "Matplotlib",
            "Seaborn",
            "Plotly",
            "Streamlit",
            "Pytest",
        ]
        pills_html = "".join(f'<span class="hg-tech-pill">{t}</span>' for t in tech_items)
        st.markdown(f'<div class="hg-card">{pills_html}</div>', unsafe_allow_html=True)

        st.subheader("Clinical Feature Dictionary")
        doc_df = get_feature_documentation()
        st.dataframe(doc_df, width="stretch", hide_index=True, height=340)

    _render_educational_disclaimer()


def render_patient_information() -> None:
    """Page 2: Validated clinical patient input form for all 13 UCI features."""
    st.title("Patient Information")
    st.caption("Enter or adjust the 13 clinical attributes, then save & validate for model scoring.")

    preset_col1, preset_col2, preset_col3 = st.columns(3)
    with preset_col1:
        if st.button("Load Lower-Risk Example", width="stretch"):
            st.session_state["patient_profile"] = dict(LOW_RISK_EXAMPLE)
            st.session_state["profile_validated"] = True
            st.rerun()
    with preset_col2:
        if st.button("Load Elevated-Risk Example", width="stretch"):
            st.session_state["patient_profile"] = dict(ELEVATED_RISK_EXAMPLE)
            st.session_state["profile_validated"] = True
            st.rerun()
    with preset_col3:
        if st.button("Reset to Baseline Defaults", width="stretch"):
            st.session_state["patient_profile"] = dict(DEFAULT_PATIENT_PROFILE)
            st.session_state["profile_validated"] = False
            st.rerun()

    current = st.session_state["patient_profile"]

    with st.form("patient_info_form"):
        st.subheader("1. Demographics & Symptoms")
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input(
                "Age (years)",
                min_value=int(NUMERIC_BOUNDS["age"][0]),
                max_value=int(NUMERIC_BOUNDS["age"][1]),
                value=int(current["age"]),
                step=1,
            )
        with c2:
            sex_label = st.selectbox(
                "Biological Sex",
                options=[0, 1],
                index=int(current["sex"]),
                format_func=lambda v: "0 — Female" if v == 0 else "1 — Male",
            )
        with c3:
            cp_keys = sorted(CP_OPTIONS.keys())
            cp_val = st.selectbox(
                "Chest Pain Type (cp)",
                options=cp_keys,
                index=cp_keys.index(int(current["cp"])),
                format_func=lambda v: CP_OPTIONS[v],
            )

        st.subheader("2. Resting Vitals, Labs & ECG")
        c4, c5, c6, c7 = st.columns(4)
        with c4:
            trestbps = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                min_value=int(NUMERIC_BOUNDS["trestbps"][0]),
                max_value=int(NUMERIC_BOUNDS["trestbps"][1]),
                value=int(current["trestbps"]),
                step=1,
            )
        with c5:
            chol = st.number_input(
                "Serum Cholesterol (mg/dl)",
                min_value=int(NUMERIC_BOUNDS["chol"][0]),
                max_value=int(NUMERIC_BOUNDS["chol"][1]),
                value=int(current["chol"]),
                step=1,
            )
        with c6:
            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl",
                options=[0, 1],
                index=int(current["fbs"]),
                format_func=lambda v: "0 — False (<= 120)" if v == 0 else "1 — True (> 120)",
            )
        with c7:
            ecg_keys = sorted(RESTECG_OPTIONS.keys())
            restecg = st.selectbox(
                "Resting ECG (restecg)",
                options=ecg_keys,
                index=ecg_keys.index(int(current["restecg"])),
                format_func=lambda v: RESTECG_OPTIONS[v],
            )

        st.subheader("3. Exercise Stress & Fluoroscopy Findings")
        c8, c9, c10 = st.columns(3)
        with c8:
            thalach = st.number_input(
                "Maximum Heart Rate Achieved (bpm)",
                min_value=int(NUMERIC_BOUNDS["thalach"][0]),
                max_value=int(NUMERIC_BOUNDS["thalach"][1]),
                value=int(current["thalach"]),
                step=1,
            )
            exang = st.selectbox(
                "Exercise-Induced Angina (exang)",
                options=[0, 1],
                index=int(current["exang"]),
                format_func=lambda v: "0 — No" if v == 0 else "1 — Yes",
            )
        with c9:
            oldpeak = st.number_input(
                "ST Depression (oldpeak)",
                min_value=float(NUMERIC_BOUNDS["oldpeak"][0]),
                max_value=float(NUMERIC_BOUNDS["oldpeak"][1]),
                value=float(current["oldpeak"]),
                step=0.1,
                format="%.1f",
            )
            slope_keys = sorted(SLOPE_OPTIONS.keys())
            slope = st.selectbox(
                "Peak Exercise ST Slope (slope)",
                options=slope_keys,
                index=slope_keys.index(int(current["slope"])),
                format_func=lambda v: SLOPE_OPTIONS[v],
            )
        with c10:
            ca_keys = sorted(ALLOWED_DISCRETE_VALUES["ca"][0])
            ca = st.selectbox(
                "Major Vessels Colored (ca: 0-3)",
                options=ca_keys,
                index=ca_keys.index(int(current["ca"])),
            )
            thal_keys = sorted(THAL_OPTIONS.keys())
            thal = st.selectbox(
                "Thalassemia Stress Result (thal)",
                options=thal_keys,
                index=thal_keys.index(int(current["thal"])),
                format_func=lambda v: THAL_OPTIONS[v],
            )

        submitted = st.form_submit_button(
            "Validate & Save Patient Profile",
            type="primary",
            width="stretch",
        )

    if submitted:
        candidate_input = {
            "age": age,
            "sex": sex_label,
            "cp": cp_val,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal,
        }
        try:
            validated = validate_patient_input(candidate_input)
            st.session_state["patient_profile"] = validated
            st.session_state["profile_validated"] = True
            st.success(
                "Patient profile validated and saved. Open **Prediction** in the sidebar "
                "to view Logistic Regression and SVM risk outputs."
            )
        except ValueError as exc:
            st.error(str(exc))

    st.markdown("### Active Patient Profile Summary")
    profile_df = pd.DataFrame(
        [
            {"Feature": k, "Value": v}
            for k, v in st.session_state["patient_profile"].items()
        ]
    )
    st.dataframe(profile_df.T, width="stretch")


def _render_prediction_card(
    title: str,
    result: PredictionResult,
    accent_class: str,
) -> None:
    """Render a clean prediction result card without claiming medical diagnosis."""
    signal_text = (
        "Elevated Statistical Risk Signal (1)"
        if result.predicted_label == 1
        else "Lower Statistical Risk Signal (0)"
    )
    prob_text = (
        f"{result.risk_probability * 100:.1f}%"
        if result.probability_supported and result.risk_probability is not None
        else "Probability unavailable"
    )
    st.markdown(
        f"""
        <div class="hg-card {accent_class}">
            <div class="hg-kpi-label">{title}</div>
            <div class="hg-kpi-value">{prob_text}</div>
            <div class="hg-kpi-sub">
                <strong>{signal_text}</strong> • Tier: {result.risk_tier}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_page(
    models: dict[str, Any],
    model_errors: dict[str, str],
) -> None:
    """Page 3: Dual-model prediction (Logistic Regression + SVM) with explanations."""
    st.title("Heart Disease Risk Prediction")
    st.caption(
        "Runs pre-trained Logistic Regression and SVM pipelines (with bundled preprocessing) "
        "on the validated patient profile."
    )

    if model_errors:
        for key, err in model_errors.items():
            st.error(
                f"Could not load `{key}` model artifact: {err} "
                "Please train models first (`python -m src.train`)."
            )

    if not models:
        st.warning("No trained models are currently available for inference.")
        _render_educational_disclaimer()
        return

    raw_profile = st.session_state["patient_profile"]
    try:
        validated = validate_patient_input(raw_profile)
    except ValueError as exc:
        st.error(f"Patient input validation failed: {exc}")
        return

    with st.expander("Review Active Validated Patient Inputs", expanded=False):
        st.json(validated)

    display_map = {
        "logistic_regression": ("Logistic Regression", "hg-card-navy"),
        "svm": ("Support Vector Machine (SVM)", "hg-card-cyan"),
    }

    predictions: dict[str, PredictionResult] = {}
    cols = st.columns(len(models))
    for idx, (key, pipeline) in enumerate(models.items()):
        label, css_cls = display_map.get(key, (key, ""))
        result = predict_single(
            pipeline, validated, threshold=DEFAULT_DECISION_THRESHOLD
        )
        predictions[label] = result
        with cols[idx]:
            _render_prediction_card(label, result, css_cls)

    st.subheader("Probability Comparison Across Models")
    prob_rows = [
        {
            "Model": name,
            "Probability (%)": round((res.risk_probability or 0.0) * 100.0, 2),
        }
        for name, res in predictions.items()
        if res.probability_supported and res.risk_probability is not None
    ]
    if prob_rows:
        fig_prob = go.Figure()
        colors = ["#0B1F3A", "#0D9488"]
        for idx, row in enumerate(prob_rows):
            fig_prob.add_trace(
                go.Bar(
                    x=[row["Probability (%)"]],
                    y=[row["Model"]],
                    orientation="h",
                    name=row["Model"],
                    text=f"{row['Probability (%)']:.1f}%",
                    textposition="outside",
                    marker_color=colors[idx % len(colors)],
                )
            )
        fig_prob.add_vline(
            x=50.0,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text="0.50 Classification Cutoff",
        )
        fig_prob.update_layout(
            xaxis={"range": [0, 108], "title": "Estimated Risk Probability (%)"},
            yaxis={"title": ""},
            height=240,
            showlegend=False,
            template="plotly_white",
            margin={"t": 25, "b": 40, "l": 20, "r": 30},
        )
        st.plotly_chart(fig_prob, width="stretch")

    st.subheader("Prediction Explanation (Model Feature Contributions)")
    if "logistic_regression" in models:
        contribs = explain_linear_contributions(
            models["logistic_regression"], validated, top_n=8
        )
        if contribs:
            contrib_df = pd.DataFrame(contribs)
            fig_exp = go.Figure(
                go.Bar(
                    x=contrib_df["contribution"],
                    y=contrib_df["feature"],
                    orientation="h",
                    marker_color=[
                        "#DC2626" if val > 0 else "#0D9488"
                        for val in contrib_df["contribution"]
                    ],
                    text=[f"{val:+.3f}" for val in contrib_df["contribution"]],
                    textposition="outside",
                )
            )
            fig_exp.update_layout(
                title="Top Logistic Regression Log-Odds Contributions for This Profile",
                xaxis_title="Contribution to Log-Odds (+ increases risk score, - decreases)",
                yaxis={"autorange": "reversed", "title": "Encoded Feature"},
                height=340,
                template="plotly_white",
                margin={"t": 45, "b": 40, "l": 20, "r": 40},
            )
            st.plotly_chart(fig_exp, width="stretch")
            st.dataframe(contrib_df, width="stretch", hide_index=True)

    _render_educational_disclaimer()


def render_model_performance(metrics_data: dict[str, Any] | None) -> None:
    """Page 4: Held-out test metrics, confusion matrices, ROC curves, and comparison."""
    st.title("Model Performance & Evaluation")
    st.caption(
        "Evaluation metrics computed strictly on the untouched UCI Cleveland held-out test set (n = 61)."
    )

    if not metrics_data:
        st.warning(
            "Saved evaluation metrics (`models/metrics.json`) were not found. "
            "Run `python -m src.evaluation` to compute and save test-set benchmarks."
        )
        _render_educational_disclaimer()
        return

    rows = []
    for model_name, vals in metrics_data.items():
        rows.append(
            {
                "Model": model_name,
                "Accuracy": vals["accuracy"],
                "Precision": vals["precision"],
                "Recall": vals["recall"],
                "F1-Score": vals["f1_score"],
                "ROC-AUC": vals["roc_auc"],
            }
        )
    summary_df = pd.DataFrame(rows).sort_values(by="ROC-AUC", ascending=False)
    st.subheader("Held-Out Test Benchmark Summary")
    st.dataframe(summary_df, width="stretch", hide_index=True)

    st.subheader("Metric Comparison & ROC Curves")
    chart_col1, chart_col2 = st.columns(2)
    comp_chart = EDA_CHARTS_DIR / "16_model_comparison.png"
    roc_chart = EDA_CHARTS_DIR / "17_roc_curve_comparison.png"

    with chart_col1:
        if comp_chart.exists():
            st.image(str(comp_chart), width="stretch")
        else:
            st.info("Comparison chart image not found in `assets/charts/`.")
    with chart_col2:
        if roc_chart.exists():
            st.image(str(roc_chart), width="stretch")
        else:
            st.info("ROC comparison chart image not found in `assets/charts/`.")

    st.subheader("Confusion Matrices")
    cm_col1, cm_col2 = st.columns(2)
    lr_cm = EDA_CHARTS_DIR / "14_lr_confusion_matrix.png"
    svm_cm = EDA_CHARTS_DIR / "15_svm_confusion_matrix.png"
    with cm_col1:
        if lr_cm.exists():
            st.image(str(lr_cm), width="stretch")
    with cm_col2:
        if svm_cm.exists():
            st.image(str(svm_cm), width="stretch")

    st.subheader("Key Analytical Interpretation")
    st.markdown(
        """
        - **Model Comparison:** Logistic Regression achieved slightly higher test `ROC-AUC` (`0.9578` vs. `0.9556`),
          `Accuracy` (`0.8689` vs. `0.8525`), `Precision` (`0.8125` vs. `0.7879`), and `F1-Score` (`0.8667` vs. `0.8525`),
          while both models achieved identical `Recall` (`0.9286`, `26/28` positive cases detected, `2` false negatives).
        - **Generalization Check:** Test metrics align closely with 5-fold cross-validation averages (`0.9082` / `0.9036` CV ROC-AUC),
          showing no evidence of overfitting on this dataset.
        - **Why Accuracy Alone Is Insufficient:** In cardiovascular risk screening, false negatives carry greater clinical consequence
          than false positives. Reviewing **Recall**, **Precision**, **F1-Score**, the **Confusion Matrix**, and **ROC-AUC** is essential.
        """
    )
    _render_educational_disclaimer()


def render_about_page() -> None:
    """Page 5: Project overview, dataset source, algorithms, limitations, and disclaimer."""
    st.title("About HeartGuard AI")
    st.caption("Growfinix Internship Project — Architecture, Methodology, and Responsible AI Scope")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class="hg-card hg-card-navy">
                <h3>Project Overview & Architecture</h3>
                <p>
                    <strong>HeartGuard AI</strong> is an end-to-end modular machine learning system structured around
                    reproducible data ingestion (<code>src/data_loader.py</code>), leakage-free preprocessing
                    (<code>src/preprocessing.py</code>), exploratory & diagnostic visualization
                    (<code>src/visualization.py</code>), cross-validated training (<code>src/train.py</code>),
                    held-out evaluation (<code>src/evaluation.py</code>), and real-time inference
                    (<code>src/prediction.py</code>).
                </p>
                <h3>Dataset Source</h3>
                <p>
                    <strong>UCI Machine Learning Repository — Heart Disease (Cleveland)</strong><br/>
                    Records: <code>303</code> patients | Attributes: <code>14</code> (13 predictors + <code>num</code>)<br/>
                    Principal Investigator: Robert Detrano, M.D., Ph.D.<br/>
                    Repository: <a href="{UCI_HEART_DISEASE_REPO_URL}" target="_blank">{UCI_HEART_DISEASE_REPO_URL}</a>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="hg-card">
                <h3>Machine Learning Pipelines</h3>
                <ul>
                    <li><strong>Preprocessing:</strong> Stratified 80/20 split; median imputation + <code>StandardScaler</code>
                        for numeric features; most-frequent imputation + <code>OneHotEncoder</code> for nominal categoricals,
                        fitted strictly on training folds.</li>
                    <li><strong>Model 1 — Logistic Regression:</strong> Tuned via 5-fold Stratified <code>GridSearchCV</code>
                        (<code>C=1.0</code>, <code>lbfgs</code>, <code>class_weight="balanced"</code>).</li>
                    <li><strong>Model 2 — Support Vector Machine:</strong> Tuned via 5-fold Stratified <code>GridSearchCV</code>
                        (<code>kernel="linear"</code>, <code>C=0.1</code>, Platt-scaled probabilities).</li>
                </ul>
                <h3>Limitations</h3>
                <ul>
                    <li>Small, single-center historical cohort (<code>n = 303</code>, collected 1988).</li>
                    <li>Multi-grade diagnosis (<code>0–4</code>) simplified into binary presence vs. absence.</li>
                    <li>Not externally validated on contemporary or multi-center clinical populations.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    _render_educational_disclaimer()


def main() -> None:
    """Render the complete HeartGuard AI multi-page Streamlit application."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="❤️",
        layout=APP_LAYOUT,
    )
    inject_custom_css()
    _ensure_session_state()

    models, model_errors = get_cached_models()
    raw_df = get_cached_dataset()
    metrics_data = get_cached_metrics()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.75rem 0.25rem 0.5rem 0.25rem;">
                <h2 style="margin:0; color:#0B1F3A; font-size:1.4rem;">❤️ {APP_TITLE}</h2>
                <p style="margin:0.2rem 0 0 0; color:#0D9488; font-size:0.85rem; font-weight:600;">
                    Clinical Analytics Prototype
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            key="nav_page",
        )
        st.divider()
        st.caption(f"Models loaded: {len(models)} / 2")
        profile_state = "Validated" if st.session_state["profile_validated"] else "Default Profile"
        st.caption(f"Patient input: {profile_state}")
        st.caption("Educational use only — not a medical diagnosis.")

    if selected_page == "Home Dashboard":
        render_home_dashboard(models, metrics_data, raw_df)
    elif selected_page == "Patient Information":
        render_patient_information()
    elif selected_page == "Prediction":
        render_prediction_page(models, model_errors)
    elif selected_page == "Model Performance":
        render_model_performance(metrics_data)
    elif selected_page == "About":
        render_about_page()


if __name__ == "__main__":
    main()
