"""Tests for the Component 1 endpoints of the React web app (frontend/api/routes_credit_risk.py).

The endpoint functions are called directly, so no HTTP client is needed. The
tests that score applications need the processed Home Credit 2024 data and are
skipped without it.
"""

import pytest
from fastapi import HTTPException

from backend.src.credit_risk.home_credit_2024.prediction import BEHAVIOUR_INPUTS
from frontend.api import routes_credit_risk as api
from frontend.components import credit_risk_assessment as assessment


THIN_FILE = {
    "applicant_reference": "Test applicant",
    "loan_type": "Cash loan",
    "requested_credit": 36000,
    "instalment": 3000,
    "term": 12,
    "interest_rate": 42,
    "income": 40000,
    "income_type": "Private sector employee",
    "family": "Married",
    "years_employed": 4,
}
WITH_RECORDS = {
    **THIN_FILE,
    "records": {
        "credit bureau records": {
            "has_record": True,
            "values": {"BUREAU_ACTIVE_COUNT": 2, "BUREAU_LATE_SHARE": 20, "BUREAU_ACTIVE_DEBT": 40000},
        },
        "instalment payments": {
            "has_record": True,
            "values": {
                "PAYMENT_numinstpaid_4499208L": 20,
                "PAYMENT_pctinstlsallpaidlate1d_3546856L": 30,
                "PAYMENT_maxdpdlast24m_143P": 20,
            },
        },
    },
    "debts": {"provided": True, "repayments": 10000, "missed_payments": 2},
}

needs_data = pytest.mark.skipif(
    assessment.form_data_signature() is None,
    reason="The processed Home Credit 2024 data is not available.",
)


def _assess(answers):
    return api.assess_applicant(api.ApplicantPayload(**answers))


def test_the_routes_other_components_rely_on_still_exist():
    paths = {getattr(route, "path", None) for route in api.router.routes}

    assert {"/api/credit-risk/datasets", "/api/credit-risk/applicant/assess"} <= paths
    assert "datasets" in api.list_datasets()


def test_the_schema_lists_every_record_type_and_its_inputs():
    schema = api.get_applicant_schema()

    assert [r["data_type"] for r in schema["records"]] == list(BEHAVIOUR_INPUTS)
    inputs = [f["column"] for r in schema["records"] for f in r["fields"]]
    assert inputs == [c for spec in BEHAVIOUR_INPUTS.values() for c in spec["inputs"]]
    assert schema["levels"] == {"average_from": pytest.approx(0.035), "higher_from": 0.05}


def test_a_ticked_record_type_needs_all_its_inputs():
    answers = {
        **THIN_FILE,
        "records": {"tax registry": {"has_record": True, "values": {"TAX_RECORD_COUNT": 5}}},
    }
    with pytest.raises(HTTPException) as error:
        api._raw(api.ApplicantPayload(**answers))

    assert error.value.status_code == 422


def test_unticked_types_are_sent_as_no_record_and_percentages_as_shares():
    raw = api._raw(api.ApplicantPayload(**WITH_RECORDS))

    assert raw[BEHAVIOUR_INPUTS["credit bureau records"]["flag"]] == 1
    assert raw[BEHAVIOUR_INPUTS["tax registry"]["flag"]] == 0
    assert "TAX_RECORD_COUNT" not in raw
    assert raw["BUREAU_LATE_SHARE"] == pytest.approx(0.20)


def test_unknown_answers_are_refused():
    for field, value in (("loan_type", "Mortgage"), ("income_type", "Astronaut")):
        with pytest.raises(HTTPException) as error:
            api._raw(api.ApplicantPayload(**{**THIN_FILE, field: value}))
        assert error.value.status_code == 422


@needs_data
def test_zero_income_is_refused():
    with pytest.raises(HTTPException) as error:
        _assess({**THIN_FILE, "income": 0})

    assert error.value.status_code == 422
    assert "income" in error.value.detail["errors"][0].lower()


@needs_data
def test_the_web_result_matches_the_streamlit_result():
    result = _assess(WITH_RECORDS)
    payload = api.ApplicantPayload(**WITH_RECORDS)
    expected = assessment.assess_application(
        api._raw(payload), api._debts(payload), api._models()
    )

    assert result["probability"] == pytest.approx(expected["probability"])
    assert result["probability_without"] == pytest.approx(expected["probability_without"])
    assert result["suggestion"] == expected["suggestion"]
    assert result["checks"] == expected["checks"]


@needs_data
def test_a_thin_file_applicant_is_assessed_with_reasons_and_a_warning():
    result = _assess(THIN_FILE)

    assert 0 < result["probability"] < 1
    assert result["level"] in {"Lower", "Average", "Higher"}
    assert not result["records_entered"]
    assert any(w.startswith("No past records") for w in result["warnings"])
    reasons = result["reasons"]
    assert reasons["raises"] or reasons["lowers"]
    assert all(r["stability"] for r in reasons["raises"] + reasons["lowers"])
    assert reasons["typical"] + reasons["change"] == pytest.approx(result["probability"] * 100)


@needs_data
def test_a_risky_applicant_gets_the_decline_suggestion_and_a_30_percent_option():
    result = _assess(WITH_RECORDS)

    assert result["suggestion"] == assessment.SUGGESTION_DECLINE
    assert result["recommendation"] == "NO"
    assert len(result["serious"]) == 2
    burden = next(o for o in result["options"] if o["removes_serious"])
    assert burden["form_changes"]["instalment"] + 10000 < 0.30 * 40000


@needs_data
def test_the_case_summary_keeps_the_fields_other_components_read():
    summary = _assess(THIN_FILE)["case_summary"]

    assert set(summary) == {
        "probability", "threshold", "recommendation", "riskCategory",
        "requestedCredit", "income", "annuity", "affordabilityConcerns",
    }
    # The other components read yearly amounts.
    assert summary["income"] == 12 * THIN_FILE["income"]
    assert summary["annuity"] == 12 * THIN_FILE["instalment"]


@needs_data
def test_the_simulator_rescores_new_amounts():
    answers = {**WITH_RECORDS, "sim_requested_credit": 20000, "sim_instalment": 1500, "sim_income": 60000}
    result = api.simulate_applicant(api.SimulationPayload(**answers))

    assert result["simulated_probability"] < result["original_probability"]
    assert result["change_points"] == pytest.approx(
        100 * (result["simulated_probability"] - result["original_probability"])
    )


@needs_data
def test_the_reports_include_the_officer_decision():
    answers = {**WITH_RECORDS, "decision": "Decline", "notes": "Payslips not provided"}
    csv = api.export_applicant_csv(api.ReportPayload(**answers)).body.decode("utf-8-sig")

    assert "Officer decision,Decline" in csv
    assert "Payslips not provided" in csv
    pdf = api.export_applicant_pdf(api.ReportPayload(**answers))
    assert pdf.body.startswith(b"%PDF")


def test_the_research_views_use_the_saved_2024_results():
    research = api.get_research()

    assert research["dataset"]["key"] == "home_credit_2024"
    assert research["headline"]["thin_file_applicants"] == 10526
    rows = research["data_types"]["thin_file:add"]
    assert [r["data_type"] for r in rows] == list(api.DATA_TYPES.values())
    previous = next(r for r in rows if r["data_type"] == "Previous loan applications")
    assert previous["roc_auc"] == pytest.approx(0.012, abs=0.0005)
    assert len(research["reliability"]["four_models"]) == 12
    assert research["fairness"]["rates"]["full:borrower type"]
    assert len(research["explanations"]["top_features"]) == 12
