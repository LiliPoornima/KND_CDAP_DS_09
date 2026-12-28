"""Tests for the Home page's Credit Risk section."""

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from backend.src.credit_risk.home_credit.prediction import (
    APPLICATION_FEATURES,
    BEHAVIOUR_INPUTS,
    FORM_FEATURES,
    SUGGESTIONS,
    cr_loan_suggestion,
    cr_prepare_home_credit_application,
    cr_stability_label,
    cr_summarize_risk_levels,
)
from frontend.components import credit_risk_assessment as assessment
from frontend.components import credit_risk_results as results


SCRIPT = (
    "from frontend.components.credit_risk_assessment import "
    "render_credit_risk_assessment\nrender_credit_risk_assessment()"
)
PREPARED = assessment.OUTPUT_ROOT / "home_credit" / "completion_run" / "prepared"
INSTALMENTS = BEHAVIOUR_INPUTS["instalment payments"]


def _metric(app, label):
    return next(item.value for item in app.metric if item.label == label)


def _assess(app):
    next(b for b in app.button if b.label == "Assess application").click().run()
    assert not app.exception
    assert not app.error
    return app


def _application(**behaviour):
    return pd.DataFrame(
        [
            {
                "NAME_CONTRACT_TYPE": "Cash loans",
                "FLAG_OWN_CAR": "N",
                "FLAG_OWN_REALTY": "Y",
                "CNT_CHILDREN": 0,
                "AMT_INCOME_TOTAL": 150000.0,
                "AMT_CREDIT": 500000.0,
                "AMT_ANNUITY": 25000.0,
                "AMT_GOODS_PRICE": np.nan,
                "NAME_INCOME_TYPE": "Working",
                "NAME_EDUCATION_TYPE": "Higher education",
                "NAME_FAMILY_STATUS": "Married",
                "NAME_HOUSING_TYPE": "House / apartment",
                "DAYS_EMPLOYED": -5 * 365.25,
                "OCCUPATION_TYPE": "Laborers",
                "CNT_FAM_MEMBERS": 2,
                **behaviour,
            }
        ]
    )


@pytest.fixture
def app():
    if not (PREPARED / "train_processed.csv").is_file():
        pytest.skip("Home Credit prepared files are not available.")
    return AppTest.from_string(SCRIPT, default_timeout=600).run()


def test_every_tab_renders_before_any_assessment(app):
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Assess an applicant",
        "Which data helps?",
        "How reliable is it?",
        "Is it fair?",
        "Why? (SHAP)",
    ]


def test_thin_file_applicant_is_assessed_with_both_models(app):
    _assess(app)
    assert _metric(app, "Risk level") in {"Lower", "Average", "Higher"}
    comparison = next(
        item.value for item in app.dataframe if "Suggestion" in item.value.columns
        and "Model" in item.value.columns
    )
    assert list(comparison["Model"]) == ["Application details only", "With past behaviour"]
    assert set(comparison["Suggestion"]) <= set(SUGGESTIONS)
    assert any("No past behaviour was entered" in m.value for m in app.markdown)


def test_full_record_applicant_uses_past_behaviour(app):
    thin = _metric(_assess(app), "Estimated risk")
    for spec in BEHAVIOUR_INPUTS.values():
        app.checkbox(key=f"cr_has_{spec['flag']}").check()
    app.number_input(key=f"cr_{INSTALMENTS['inputs'][0]}").set_value(40.0)
    _assess(app)

    raw = app.session_state["cr_submission"]["raw"]
    assert all(raw.loc[0, spec["flag"]] == 1 for spec in BEHAVIOUR_INPUTS.values())
    assert raw.loc[0, INSTALMENTS["inputs"][0]] == pytest.approx(0.40)
    assert _metric(app, "Estimated risk") != thin
    assert not any("No past behaviour was entered" in m.value for m in app.markdown)


def test_assessment_stays_visible_when_the_simulator_changes(app):
    _assess(app)
    before = _metric(app, "Estimated risk")

    app.number_input(key="sim_AMT_CREDIT_1").set_value(200000.0).run()

    assert not app.exception
    assert _metric(app, "Estimated risk") == before
    assert _metric(app, "New estimate") != before


def test_reasons_start_from_the_real_average_risk(app):
    _assess(app)
    reasons = app.session_state["cr_submission"]["cache"]["reasons"]
    estimate = float(_metric(app, "Estimated risk").rstrip("%"))
    levels = pd.read_csv(results.RESULTS_ROOT / results.FORM_RUN / "risk_levels.csv")
    levels = levels[(levels["model"] == "With past behaviour") & (levels["borrower_type"] == "All")]
    average = 100 * levels["recorded_difficulty"].sum() / levels["applicants"].sum()

    assert estimate - reasons["Points"].sum() == pytest.approx(average, abs=1.0)
    assert {"Type", "Stable_in", "Stability"} <= set(reasons.columns)


def test_a_type_without_a_record_is_sent_as_zeros():
    raw = _application(
        **{INSTALMENTS["flag"]: 0, INSTALMENTS["inputs"][0]: 0.9, INSTALMENTS["inputs"][1]: 12.0}
    )
    prepared = cr_prepare_home_credit_application(raw, FORM_FEATURES)
    assert list(prepared.columns) == FORM_FEATURES
    assert prepared.loc[0, INSTALMENTS["flag"]] == 0
    assert (prepared[INSTALMENTS["inputs"]] == 0).all(axis=None)

    raw[INSTALMENTS["flag"]] = 1
    prepared = cr_prepare_home_credit_application(raw, FORM_FEATURES)
    assert prepared.loc[0, INSTALMENTS["inputs"][0]] == pytest.approx(0.9)
    assert list(cr_prepare_home_credit_application(raw).columns) == APPLICATION_FEATURES


def test_loan_suggestion_covers_every_outcome():
    give, check, decline = SUGGESTIONS
    assert cr_loan_suggestion("Lower", [], []) == give
    assert cr_loan_suggestion("Average", [], ["unusual amount"]) == check
    assert cr_loan_suggestion("Lower", ["missed payments"], []) == check
    assert cr_loan_suggestion("Higher", [], []) == check
    assert cr_loan_suggestion("Higher", ["burden over 30%"], []) == decline


def test_stability_label_boundaries():
    assert cr_stability_label(5).startswith("Stable")
    assert cr_stability_label(4).startswith("Mostly stable")
    assert cr_stability_label(3).startswith("Mostly stable")
    assert cr_stability_label(2).startswith("Check by hand")
    assert cr_stability_label(0).startswith("Check by hand")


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
    checks = " ".join(assessment._build_checks(applicant, raw, "Lower", debts, False))

    assert "50% of income" in checks
    assert "missed payments" in checks
    assert "No past behaviour was entered" in checks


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
