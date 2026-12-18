"""Tests for the Home page's Credit Risk section."""

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from backend.src.credit_risk.experiments.cr_application_model_results import (
    cr_save_application_model_results,
)
from backend.src.credit_risk.home_credit.prediction import cr_summarize_risk_levels
from frontend.components import credit_risk_assessment as assessment
from frontend.components import credit_risk_results as results


SCRIPT = (
    "from frontend.components.credit_risk_assessment import "
    "render_credit_risk_assessment\nrender_credit_risk_assessment()"
)
PREPARED = assessment.OUTPUT_ROOT / "home_credit" / "completion_run" / "prepared"


def _metric(app, label):
    return next(item.value for item in app.metric if item.label == label)


@pytest.fixture
def app():
    if not (PREPARED / "train_processed.csv").is_file():
        pytest.skip("Home Credit prepared files are not available.")
    return AppTest.from_string(SCRIPT, default_timeout=400).run()


def test_results_are_shown_before_any_assessment(app):
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Assess an applicant",
        "How reliable is it?",
        "Is it fair?",
        "What drives risk?",
        "Extra check: other countries",
    ]
    metrics = pd.read_csv(results.RESULTS_ROOT / results.STUDY_RUN / "scenario_metrics.csv")
    full = metrics[metrics["scenario"] == "full"].set_index("model")["roc_auc"]
    summary = next(
        item.value for item in app.dataframe if "Same top 10 reasons" in item.value.columns
    ).set_index("Model")["Ranking with past behaviour"]
    pd.testing.assert_series_equal(
        summary, full.loc[summary.index], check_names=False, check_dtype=False
    )
    assert any("Which past-behaviour records help most" in m.value for m in app.markdown)


def test_fairness_works_for_every_model_and_group(app):
    for model in results.MODEL_COLORS:
        for group in results.GROUP_FILE_KEYS:
            app.selectbox(key="credit_home_fairness_model").set_value(model)
            app.selectbox(key="credit_home_fairness_group").set_value(group).run()
            assert not app.exception


def test_assessment_stays_visible_when_the_simulator_changes(app):
    next(b for b in app.button if b.label == "Assess application").click().run()
    assert not app.exception
    assert not app.error
    assert _metric(app, "Risk level") in {"Lower", "Average", "Higher"}
    before = _metric(app, "Estimated risk")

    app.number_input(key="sim_AMT_CREDIT_1").set_value(200000.0).run()

    assert not app.exception
    assert _metric(app, "Estimated risk") == before
    assert _metric(app, "New estimate") != before


def test_reasons_start_from_the_real_average_risk(app):
    next(b for b in app.button if b.label == "Assess application").click().run()
    reasons = app.session_state["cr_submission"]["cache"]["reasons"]
    estimate = float(_metric(app, "Estimated risk").rstrip("%"))
    levels = pd.read_csv(results.RESULTS_ROOT / results.THIN_FILE_RUN / "risk_levels.csv")
    average = 100 * levels["recorded_difficulty"].sum() / levels["applicants"].sum()

    assert estimate - reasons["Points"].sum() == pytest.approx(average, abs=1.0)


def test_checks_warn_about_facts_the_model_does_not_see():
    raw = pd.DataFrame(
        [
            {
                "AMT_INCOME_TOTAL": 100000.0,
                "AMT_ANNUITY": 20000.0,
                "NAME_INCOME_TYPE": "Working",
                "OCCUPATION_TYPE": "Drivers",
                "FLAG_OWN_CAR": "N",
                "FLAG_OWN_REALTY": "N",
            }
        ]
    )
    applicant = pd.DataFrame(
        [{"ANNUITY_TO_INCOME_RATIO": 0.2, "CREDIT_TO_INCOME_RATIO": 2.0}]
    )
    debts = {
        "provided": True,
        "repayments": 30000.0,
        "missed_payments": 2,
        "credit_history": "No known adverse history",
    }
    checks = " ".join(assessment._build_checks(applicant, raw, "Lower", debts))

    assert "50% of income" in checks
    assert "missed payments" in checks


def test_risk_levels_count_every_applicant():
    table = cr_summarize_risk_levels(
        pd.Series([0, 0, 1, 1]), np.array([0.02, 0.08, 0.10, 0.40]), 0.10
    ).set_index("level")

    assert table["applicants"].to_dict() == {"Lower": 1, "Average": 1, "Higher": 2}
    assert table.loc["Higher", "difficulty_rate"] == 1.0


def test_installment_is_compared_with_income_for_the_same_period():
    raw = pd.DataFrame(
        [
            {
                "AMT_INCOME_TOTAL": 150000.0,
                "AMT_ANNUITY": 25000.0,
                "CNT_FAM_MEMBERS": 2,
                "CNT_CHILDREN": 0,
            }
        ]
    )
    assert assessment._validate_application(raw) == ([], [])
    raw["AMT_ANNUITY"] = 160000.0
    assert len(assessment._validate_application(raw)[1]) == 1


def test_saved_thin_file_results_count_applicants(tmp_path):
    metrics = {name: 0.5 for name in (
        "threshold", "accuracy", "precision", "recall", "f1_score", "roc_auc",
        "pr_auc_average_precision", "brier_score", "log_loss",
        "expected_calibration_error",
    )}
    metrics["confusion_matrix"] = np.array([[5, 2], [1, 3]])
    metrics["calibration_bins"] = [{"bin": 0, "count": 11}]
    bundle = {
        "test_metrics": metrics,
        "risk_levels": pd.DataFrame({"level": ["Lower"], "applicants": [11]}),
        "no_history_metrics": None,
        "fairness_results": {"age": {"group_metrics": pd.DataFrame({"n": [11]})}},
        "fairness_uncertainty": {
            "age": {"disparity_confidence_intervals": pd.DataFrame({"estimate": [0.1]})}
        },
    }

    cr_save_application_model_results(bundle, tmp_path)

    saved = pd.read_csv(tmp_path / "metrics.csv").iloc[0]
    assert (saved["applicants"], saved["recorded_difficulty"]) == (11, 4)
