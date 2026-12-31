from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1 import (
    applicant_feature_contract as contract,
)
from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.pipeline_common import (
    DIMENSIONS,
    REPORT_DIR,
)

stage20 = importlib.import_module(
    "scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.20_build_applicant_feature_contract"
)


def response(code: int, variable: str) -> contract.ApplicantResponse:
    label = contract.RESPONSE_CODES[variable][code]
    state = (
        contract.ResponseState.DONT_KNOW if label == "Don't know"
        else contract.ResponseState.REFUSED if label == "Refused"
        else contract.ResponseState.ANSWERED
    )
    return contract.ApplicantResponse(
        state,
        code,
        {"captured_at": "2026-01-01T00:00:00Z", "capture_method": "BANK_OFFICER", "operator_id": "test"},
    )


def valid_provenance() -> dict[str, str]:
    return {"captured_at": "2026-01-01T00:00:00Z", "capture_method": "BANK_OFFICER", "operator_id": "test"}


def test_questionnaire_has_source_mapping_and_preserves_frozen_16() -> None:
    items = stage20.build_questionnaire_items()
    assert len(items) == 39
    assert {item["question_id"] for item in items} >= {"con24", "con25", "fin1", "wp19480_r", "fin17a", "fin18", "fin24a"}
    assert [name for variables in DIMENSIONS.values() for name in variables] == [
        "con1", "internet_use", "con9", "con12", "account_fin", "fin2",
        "fin25e2", "fin26a", "fin26b", "con18", "con19", "con21", "con23",
        "saved", "fin24a", "fin24b",
    ]
    for item in items:
        required = {
            "question_id", "source_variable", "dimension", "official_source_question",
            "proposed_bank_wording", "response_type", "response_options",
            "official_response_codes", "required_or_conditional", "parent_question_id",
            "conditional_display_logic", "missing_response_handling", "dont_know_handling",
            "refused_handling", "not_applicable_handling", "indicator_transformation_rule",
            "evidence_source", "verification_status", "remaining_limitations",
        }
        assert required <= item.keys()


@pytest.mark.parametrize(
    ("con24", "con25", "expected"),
    [(1, None, 1.0), (2, 1, 1.0), (2, 2, 0.0), (None, 1, None), (2, 8, None)],
)
def test_internet_use_conservative_construction(con24, con25, expected) -> None:
    responses = {"con24": response(con24, "con24")} if con24 is not None else {}
    if con25 is None:
        responses["con25"] = contract.ApplicantResponse(
            contract.ResponseState.NOT_ASKED, None, valid_provenance()
        )
    else:
        responses["con25"] = response(con25, "con25")
    assert contract.derive_internet_use(responses) == expected


def test_reverse_coding_resilience_mapping_and_dimension_coverage() -> None:
    assert contract.RESPONSE_MAPPINGS["con21"] == {1: 0.0, 2: 1.0}
    assert contract.RESPONSE_MAPPINGS["con23"] == {1: 0.0, 2: 1.0}
    assert contract.RESPONSE_MAPPINGS["fin24b"] == {1: 0.0, 2: 1 / 3, 3: 2 / 3, 4: 1.0}
    responses = {
        "con1": response(1, "con1"),
        "con24": response(1, "con24"),
        "con25": contract.ApplicantResponse(contract.ResponseState.NOT_ASKED, None, valid_provenance()),
        "con9": response(1, "con9"),
        "con12": response(2, "con12"),
        "con18": response(1, "con18"),
        "con19": response(1, "con19"),
        "con21": response(2, "con21"),
        "con23": response(2, "con23"),
        "fin2": response(2, "fin2"),
        "fin24b": response(4, "fin24b"),
    }
    result = contract.transform_applicant(responses, country_code="LKA")
    connectivity = result["dimensions"]["Digital Connectivity"]
    assert connectivity["score"] == pytest.approx((1 + 1 + 1 + 0.75) / 4)
    assert connectivity["valid_indicator_count"] == 4
    assert connectivity["maximum_indicator_count"] == 4
    assert connectivity["coverage_pct"] == 100
    assert result["dimensions"]["Financial Access"]["score"] == 0.0
    assert result["dimensions"]["Financial Resilience"]["score"] == 1.0
    assert result["dimensions"]["Digital Safety"]["authorized_for_live_assessment"] is False
    assert result["profile_assignment_permitted"] is False


def test_non_substantive_values_and_missing_are_not_scored_as_no() -> None:
    responses = {
        "con1": response(3, "con1"),
        "fin2": response(4, "fin2"),
        "con9": contract.ApplicantResponse(contract.ResponseState.MISSING, None),
    }
    result = contract.transform_applicant(responses, country_code="LKA")
    assert result["indicators"]["con1"] is None
    assert result["indicators"]["fin2"] is None
    assert result["dimensions"]["Digital Connectivity"]["valid_indicator_count"] == 0
    assert result["dimensions"]["Financial Access"]["valid_indicator_count"] == 0


def test_routes_reject_out_of_route_and_required_missing_child() -> None:
    responses = {"con1": response(2, "con1"), "con9": response(1, "con9")}
    errors = contract.validate_prospective_routes(responses)
    assert any(error["code"] == "CONTRADICTORY_OUT_OF_ROUTE_RESPONSE" and error["question_id"] == "con9" for error in errors)
    responses = {"con1": response(1, "con1")}
    errors = contract.validate_prospective_routes(responses)
    assert any(error["code"] == "REQUIRED_CONDITIONAL_RESPONSE_MISSING" and error["question_id"] == "con9" for error in errors)


def test_account_and_saved_fail_closed_without_required_construct_metadata() -> None:
    result = contract.transform_applicant({}, country_code="LKA")
    assert result["indicators"]["account_fin"] is None
    assert result["indicators"]["saved"] is None
    assert "account_fin" in result["unresolved_indicators"]
    assert "saved" in result["unresolved_indicators"]
    assert result["profile_assignment_permitted"] is False


def test_account_fin_construct_uses_components_and_official_availability() -> None:
    components = ["fin1", "fin2", "wp19516_r", "wp19508_r", "wp19523_r", "wp21389_r", "wp21385_r", "wp19504_r", "wp21393_r"]
    responses = {name: response(2, name) for name in components}
    no_account = contract.transform_applicant(responses, country_code="LKA", module_availability={"I24": True, "M24": True})
    assert no_account["indicators"]["account_fin"] == 0.0
    responses["wp19508_r"] = response(1, "wp19508_r")
    yes_account = contract.transform_applicant(responses, country_code="LKA", module_availability={"I24": True, "M24": True})
    assert yes_account["indicators"]["account_fin"] == 1.0
    unresolved = contract.transform_applicant(responses, country_code="LKA")
    assert unresolved["indicators"]["account_fin"] is None


def test_saved_reuses_route_aware_construction_when_route_is_complete() -> None:
    no_saving = {
        "fin17a": response(2, "fin17a"),
        "fin17b": contract.ApplicantResponse(contract.ResponseState.NOT_ASKED, None, valid_provenance()),
        "fin17c": response(2, "fin17c"),
        "fin17f": contract.ApplicantResponse(contract.ResponseState.NOT_ASKED, None, valid_provenance()),
        "fin18": response(2, "fin18"),
        "wp19480_r": response(2, "wp19480_r"),
    }
    result = contract.transform_applicant(no_saving, country_code="LKA", module_availability={"M24": True})
    assert result["indicators"]["saved"] == 0.0
    yes_saving = {
        "fin17a": response(1, "fin17a"),
        "fin17b": contract.ApplicantResponse(contract.ResponseState.NOT_ASKED, None, valid_provenance()),
        "fin17c": response(2, "fin17c"),
        "fin17f": response(2, "fin17f"),
        "fin18": contract.ApplicantResponse(contract.ResponseState.NOT_ASKED, None, valid_provenance()),
        "wp19480_r": response(2, "wp19480_r"),
    }
    yes_result = contract.transform_applicant(yes_saving, country_code="LKA", module_availability={"M24": True})
    assert yes_result["indicators"]["saved"] == 1.0


def test_fin24a_requires_verified_localization_and_stays_blocked_without_it() -> None:
    responses = {"fin24": response(1, "fin24"), "fin24a": response(3, "fin24a")}
    result = contract.transform_applicant(responses, country_code="LKA")
    assert result["indicators"]["fin24a"] == 1.0
    assert "fin24a" in result["unresolved_indicators"]
    assert result["profile_assignment_permitted"] is False


def test_invalid_code_provenance_and_contradiction_return_structured_errors() -> None:
    responses = {
        "con1": contract.ApplicantResponse(contract.ResponseState.ANSWERED, 7, valid_provenance()),
        "con9": contract.ApplicantResponse(contract.ResponseState.ANSWERED, 1, None),
        "con18": contract.ApplicantResponse(contract.ResponseState.NOT_ASKED, None, valid_provenance()),
    }
    result = contract.transform_applicant(responses, country_code="LKA")
    codes = {error["code"] for error in result["validation_errors"]}
    assert {"INVALID_RESPONSE_CODE", "PROVENANCE_REQUIRED"} <= codes
    assert result["assessment_readiness"] == "BLOCKED"
    assert result["profile_assignment_permitted"] is False


def test_stage20_candidate_json_schemas_validate_and_reject_bad_codes() -> None:
    request_schema = json.loads((stage20.PACKAGE_DIR / "20_candidate_request.schema.json").read_text(encoding="utf-8"))
    response_schema = json.loads((stage20.PACKAGE_DIR / "20_candidate_response.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(request_schema)
    Draft202012Validator.check_schema(response_schema)
    good = {
        "assessment_contract_version": contract.ASSESSMENT_CONTRACT_VERSION,
        "questionnaire_version": contract.QUESTIONNAIRE_VERSION,
        "country_code": "LKA",
        "module_availability": {"I24": True, "M24": True, "evidence_source": "test mapping"},
        "localization": {"country_code": "LKA", "currency": None, "benchmark_id": "unresolved", "amount": None, "evidence_source": None, "verification_status": "UNRESOLVED"},
        "responses": {"con1": {"state": "ANSWERED", "source_code": 1, "provenance": valid_provenance()}},
    }
    assert Draft202012Validator(request_schema).is_valid(good)
    bad = json.loads(json.dumps(good))
    bad["responses"]["con1"]["source_code"] = 77
    assert not Draft202012Validator(request_schema).is_valid(bad)
    bad_state = json.loads(json.dumps(good))
    bad_state["responses"]["con1"]["source_code"] = 3
    assert not Draft202012Validator(request_schema).is_valid(bad_state)
    candidate_response = contract.transform_applicant({}, country_code="LKA")
    assert Draft202012Validator(response_schema).is_valid(candidate_response)


def test_training_parity_reports_are_independent_and_complete() -> None:
    indicator = pd_read(REPORT_DIR / "20_training_form_indicator_parity.csv")
    dimensions = pd_read(REPORT_DIR / "20_training_form_dimension_parity.csv")
    assert len(indicator) == 16
    assert len(dimensions) == 5
    assert indicator["cohort_n"].eq(44_116).all()
    assert not indicator.loc[indicator["indicator"].eq("account_fin"), "exact_parity_established"].iloc[0]
    assert indicator.loc[indicator["indicator"].eq("account_fin"), "comparable_respondents"].iloc[0] == 0
    assert dimensions.loc[dimensions["dimension"].eq("Financial Access"), "unverifiable_scores"].iloc[0] == 44_116


def pd_read(path: Path):
    import pandas as pd
    return pd.read_csv(path)
