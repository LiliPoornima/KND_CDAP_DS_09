import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from frontend.api.routes_component02_assessment import (
    MODEL_VARIABLES,
    Component02AssessmentRequest,
    assess_component02,
)


def base_payload():
    response_keys = [
        "con1", "con9", "con12", "con24", "con25", "fin2", "con18", "con19",
        "con21", "con23", "fin24", "fin24a", "fin24b", "receive_wages", "receive_transfers",
    ]
    responses = {key: {"state": "MISSING"} for key in response_keys}
    for key in ("con9", "con12", "con25", "con18", "con19", "con21", "con23", "fin24a"):
        responses[key] = {"state": "NOT_ASKED"}
    return {
        "application_reference": "APP-2026-0418",
        "form_schema_version": "2O-Y-v2.0",
        "responses": responses,
    }


def test_valid_form_is_validated_but_explicitly_blocked_without_scoring():
    payload = Component02AssessmentRequest.model_validate(base_payload())
    result = assess_component02(payload)
    assert result["status"] == "NOT_READY"
    assert result["model_variables"] == list(MODEL_VARIABLES)
    assert len(result["model_variables"]) == 19
    assert result["scores"] is None
    assert result["profile"] is None
    assert {item["variable"] for item in result["source_blockers"]} >= {"receive_wages", "receive_transfers"}


def test_original_codes_and_distinct_missing_states_are_accepted():
    payload = base_payload()
    payload["responses"]["receive_wages"] = {"state": "ANSWERED", "code": 5}
    payload["responses"]["receive_transfers"] = {"state": "NOT_APPLICABLE"}
    parsed = Component02AssessmentRequest.model_validate(payload)
    assert parsed.responses["receive_wages"].code == 5
    assert parsed.responses["receive_transfers"].state == "NOT_APPLICABLE"


def test_invalid_response_code_is_rejected():
    payload = base_payload()
    payload["responses"]["con12"] = {"state": "ANSWERED", "code": 5}
    with pytest.raises(ValidationError, match="Unsupported response code for con12"):
        Component02AssessmentRequest.model_validate(payload)


def test_conditional_question_must_be_not_asked_when_route_is_closed():
    payload = base_payload()
    payload["responses"]["con25"] = {"state": "ANSWERED", "code": 1}
    with pytest.raises(ValidationError, match="con25 must be NOT_ASKED"):
        Component02AssessmentRequest.model_validate(payload)

@pytest.mark.parametrize("con24_code", [2, 3, 4])
def test_internet_follow_up_route_accepts_no_unknown_and_refused(con24_code):
    payload = base_payload()
    payload["responses"]["con24"] = {"state": "ANSWERED", "code": con24_code}
    payload["responses"]["con25"] = {"state": "MISSING"}
    parsed = Component02AssessmentRequest.model_validate(payload)
    assert parsed.responses["con25"].state == "MISSING"


def test_form_schema_matches_official_con24_codes_and_follow_up_route():
    schema_path = (
        Path(__file__).resolve().parents[2]
        / "data/financial_inclusion/reference/component02_customer_assessment_form_schema_v2.0.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    questions = {
        question["source_variable"]: question
        for section in schema["sections"]
        for question in section["questions"]
    }
    assert [option["code"] for option in questions["con24"]["options"]] == [1, 2, 3, 4]
    assert questions["con25"]["visibility_rule"] == "Display only when con24=2,3,4"


def test_boolean_is_not_an_integer_source_code():
    payload = base_payload()
    payload["responses"]["con1"] = {"state": "ANSWERED", "code": True}
    with pytest.raises(ValidationError):
        Component02AssessmentRequest.model_validate(payload)
