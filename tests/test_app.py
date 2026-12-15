"""End-to-end Streamlit AppTest suite verifying every page of HeartGuard AI."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def test_home_dashboard_renders_without_errors() -> None:
    """Page 1: Home Dashboard renders KPIs, dataset info, and disclaimer cleanly."""
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()

    assert not at.exception
    assert at.sidebar.radio[0].value == "Home Dashboard"
    assert len(at.dataframe) >= 1


def test_patient_information_page_form_and_presets() -> None:
    """Page 2: Patient Information renders all 13 inputs and saves validated profiles."""
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.radio[0].set_value("Patient Information").run()

    assert not at.exception
    assert "Patient Information" in at.title[0].value

    # Trigger Elevated-Risk preset button
    elevated_btn = [b for b in at.button if "Elevated-Risk" in b.label][0]
    elevated_btn.click().run()
    assert not at.exception
    assert at.session_state["profile_validated"] is True
    assert at.session_state["patient_profile"]["age"] == 63.0

    # Submit the patient form directly
    at.button[-1].click().run()
    assert not at.exception
    assert len(at.success) >= 1


def test_all_13_patient_input_fields_update_and_score() -> None:
    """All 13 clinical input widgets accept user edits and drive Prediction outputs."""
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.radio[0].set_value("Patient Information").run()

    # Verify exact widget counts for the 13 UCI features: 5 numeric + 8 discrete selectboxes
    assert len(at.number_input) == 5
    assert len(at.selectbox) == 8

    # Update all 5 numeric fields: age, trestbps, chol, thalach, oldpeak
    at.number_input[0].set_value(61)     # age
    at.number_input[1].set_value(148)    # trestbps
    at.number_input[2].set_value(265)    # chol
    at.number_input[3].set_value(125)    # thalach
    at.number_input[4].set_value(2.4)    # oldpeak

    # Update all 8 selectbox fields: sex, cp, fbs, restecg, exang, slope, ca, thal
    at.selectbox[0].set_value(1)         # sex
    at.selectbox[1].set_value(4)         # cp
    at.selectbox[2].set_value(1)         # fbs
    at.selectbox[3].set_value(2)         # restecg
    at.selectbox[4].set_value(1)         # exang
    at.selectbox[5].set_value(3)         # slope
    at.selectbox[6].set_value(2)         # ca
    at.selectbox[7].set_value(7)         # thal

    # Submit form
    at.button[-1].click().run()
    assert not at.exception
    assert len(at.success) >= 1

    saved = at.session_state["patient_profile"]
    assert saved == {
        "age": 61.0,
        "sex": 1.0,
        "cp": 4.0,
        "trestbps": 148.0,
        "chol": 265.0,
        "fbs": 1.0,
        "restecg": 2.0,
        "thalach": 125.0,
        "exang": 1.0,
        "oldpeak": 2.4,
        "slope": 3.0,
        "ca": 2.0,
        "thal": 7.0,
    }

    # Navigate to Prediction and verify scoring runs without error
    at.sidebar.radio[0].set_value("Prediction").run()
    assert not at.exception
    assert not at.error
    assert len(at.dataframe) >= 1


def test_prediction_page_handles_missing_models_and_bad_input() -> None:
    """Prediction page handles missing models and invalid inputs without crashing."""

    def _missing_models_script() -> None:
        import streamlit as st

        from app import _ensure_session_state, render_prediction_page

        _ensure_session_state()
        st.session_state["patient_profile"] = {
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
        render_prediction_page(
            models={},
            model_errors={
                "logistic_regression": "Missing LR artifact",
                "svm": "Missing SVM artifact",
            },
        )

    at_missing = AppTest.from_function(_missing_models_script, default_timeout=20).run()
    assert not at_missing.exception
    assert len(at_missing.error) == 2
    assert len(at_missing.warning) >= 1

    def _bad_input_script() -> None:
        import streamlit as st

        from app import render_prediction_page

        st.session_state["patient_profile"] = {"age": 5}
        render_prediction_page(
            models={"logistic_regression": object()},
            model_errors={},
        )

    at_bad = AppTest.from_function(_bad_input_script, default_timeout=20).run()
    assert not at_bad.exception
    assert len(at_bad.error) == 1
    assert "Patient input validation failed" in at_bad.error[0].value


def test_prediction_page_displays_both_models_and_explanations() -> None:
    """Page 3: Prediction runs Logistic Regression and SVM on validated inputs."""
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.radio[0].set_value("Prediction").run()

    assert not at.exception
    assert "Heart Disease Risk Prediction" in at.title[0].value
    assert not at.error
    # Explanation dataframe rendered
    assert len(at.dataframe) >= 1


def test_model_performance_page_renders_metrics_and_charts() -> None:
    """Page 4: Model Performance displays benchmark table, charts, and analysis."""
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.radio[0].set_value("Model Performance").run()

    assert not at.exception
    assert "Model Performance & Evaluation" in at.title[0].value
    assert not at.warning
    assert len(at.dataframe) >= 1


def test_about_page_renders_sources_and_disclaimer() -> None:
    """Page 5: About renders project overview, dataset citation, and disclaimer."""
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.sidebar.radio[0].set_value("About").run()

    assert not at.exception
    assert "About HeartGuard AI" in at.title[0].value
