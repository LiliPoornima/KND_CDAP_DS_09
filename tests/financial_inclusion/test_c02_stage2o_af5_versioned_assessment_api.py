import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from frontend.api.routes_component02_assessment import router
from frontend.api.routes_component02_assessment import (
    MODEL_VARIABLES,
    Component02AssessmentRequest,
    assess_component02,
)


def base_payload():
    response_keys = [
        "con1", "con9", "con12", "con24", "con25", "fin2", "con18", "con19",
        "con21", "con23", "fin24", "fin24a", "fin24b",
    ]
    responses = {key: {"state": "MISSING"} for key in response_keys}
    for key in ("con9", "con12", "con25", "con18", "con19", "con21", "con23", "fin24a"):
        responses[key] = {"state": "NOT_ASKED"}
    return {
        "application_reference": "APP-2026-0418",
        "form_schema_version": "2O-Y-v2.0",
        "responses": responses,
    }


def test_valid_form_returns_explicit_unavailable_dimensions_without_a_profile():
    payload = Component02AssessmentRequest.model_validate(base_payload())
    result = assess_component02(payload)
    assert result["status"] == "insufficient_data"
    assert result["model_variables"] == list(MODEL_VARIABLES)
    assert len(result["model_variables"]) == 19
    assert result["dimension_scores"]["connectivity__score"] is None
    assert result["profile"] is None
    assert result["profile_unavailable_reason"]
    assert result["kmeans"]["used"] is False
    assert result["shap"]["available"] is False
    assert result["dimensions"]["financial_access__score"]["status"] == "unavailable"
    assert result["dimensions"]["digital_financial_usage__score"]["status"] == "unavailable"
    assert {item["variable"] for item in result["source_blockers"]} >= {"receive_wages", "receive_transfers"}


def test_assessment_endpoint_returns_json_with_original_model_metadata():
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post("/api/component02/v1/assess", json=base_payload())

    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "insufficient_data"
    assert result["model_variable_count"] == 19
    assert result["source_responses"]["con1"]["state"] == "MISSING"
    assert result["source_responses"]["con9"]["state"] == "NOT_ASKED"
    assert result["profile"] is None


def test_macro_outputs_are_not_part_of_the_customer_response_contract():
    payload = base_payload()
    payload["responses"]["receive_wages"] = {"state": "ANSWERED", "code": 5}
    with pytest.raises(ValidationError, match="extra"):
        Component02AssessmentRequest.model_validate(payload)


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


@pytest.mark.parametrize(
    ("con24", "con25", "expected"),
    [
        ({"state": "ANSWERED", "code": 1}, {"state": "NOT_ASKED"}, 1),
        ({"state": "ANSWERED", "code": 2}, {"state": "ANSWERED", "code": 1}, 1),
        ({"state": "ANSWERED", "code": 2}, {"state": "ANSWERED", "code": 2}, 0),
        ({"state": "MISSING"}, {"state": "NOT_ASKED"}, None),
        ({"state": "ANSWERED", "code": 3}, {"state": "MISSING"}, None),
    ],
)
def test_internet_use_construction_preserves_unobserved_states(con24, con25, expected):
    from frontend.api.routes_component02_assessment import (
        Component02Response,
        derive_internet_use,
    )

    assert derive_internet_use(
        Component02Response.model_validate(con24),
        Component02Response.model_validate(con25),
    ) == expected


def test_verified_responses_produce_only_supported_dimension_scores():
    payload = base_payload()
    responses = payload["responses"]
    responses.update({
        "con1": {"state": "ANSWERED", "code": 1},
        "con9": {"state": "ANSWERED", "code": 1},
        "con12": {"state": "ANSWERED", "code": 1},
        "con24": {"state": "ANSWERED", "code": 1},
        "con25": {"state": "NOT_ASKED"},
        "fin2": {"state": "ANSWERED", "code": 1},
        "con18": {"state": "ANSWERED", "code": 1},
        "con19": {"state": "ANSWERED", "code": 1},
        "con21": {"state": "ANSWERED", "code": 2},
        "con23": {"state": "ANSWERED", "code": 2},
        "fin24": {"state": "ANSWERED", "code": 1},
        "fin24a": {"state": "ANSWERED", "code": 3},
        "fin24b": {"state": "ANSWERED", "code": 4},
    })
    result = assess_component02(Component02AssessmentRequest.model_validate(payload))
    assert result["dimension_scores"]["connectivity__score"] == 1.0
    assert result["dimension_scores"]["digital_safety__score"] == 1.0
    assert result["dimension_scores"]["financial_resilience__score"] == pytest.approx(0.5)
    assert result["dimension_valid_item_counts"]["financial_access__score"] == 1
    assert result["dimension_scores"]["financial_access__score"] is None
    assert result["dimension_scores"]["digital_financial_usage__score"] is None
    assert result["profile"] is None
    assert result["kmeans"]["used"] is False
    assert result["model_inputs"]["receive_wages"] is None
    assert result["model_inputs"]["receive_transfers"] is None
    assert result["recommendation_status"] == "partial_assessment"
    assert result["source_responses"]["fin2"] == {"state": "ANSWERED", "code": 1}


def test_boolean_is_not_an_integer_source_code():
    payload = base_payload()
    payload["responses"]["con1"] = {"state": "ANSWERED", "code": True}
    with pytest.raises(ValidationError):
        Component02AssessmentRequest.model_validate(payload)


def test_separate_dont_know_and_refused_states_are_preserved():
    payload = base_payload()
    payload["responses"]["con1"] = {"state": "DON'T_KNOW"}
    payload["responses"]["con9"] = {"state": "NOT_ASKED"}
    payload["responses"]["con12"] = {"state": "NOT_ASKED"}
    parsed = Component02AssessmentRequest.model_validate(payload)
    assert parsed.responses["con1"].state == "DON'T_KNOW"
    assert parsed.responses["con1"].code is None


def test_gap_cards_use_authoritative_dimension_status_and_score():
    payload = base_payload()
    responses = payload["responses"]
    responses.update({
        "con1": {"state": "ANSWERED", "code": 1},
        "con9": {"state": "ANSWERED", "code": 1},
        "con12": {"state": "ANSWERED", "code": 1},
        "con24": {"state": "ANSWERED", "code": 1},
        "con25": {"state": "NOT_ASKED"},
        "con18": {"state": "ANSWERED", "code": 1},
        "con19": {"state": "ANSWERED", "code": 1},
        "con21": {"state": "ANSWERED", "code": 2},
        "con23": {"state": "ANSWERED", "code": 2},
        "fin24": {"state": "ANSWERED", "code": 1},
        "fin24a": {"state": "ANSWERED", "code": 3},
        "fin24b": {"state": "ANSWERED", "code": 4},
    })
    result = assess_component02(Component02AssessmentRequest.model_validate(payload))

    for feature, gap_key in (
        ("connectivity__score", "connectivity"),
        ("digital_safety__score", "digital_safety"),
        ("financial_resilience__score", "financial_resilience"),
        ("financial_access__score", "financial_access"),
        ("digital_financial_usage__score", "digital_financial_usage"),
    ):
        gap = result["gaps"][gap_key]
        assert gap["dimension_score_column"] == feature
        dimension = result["dimensions"][feature]
        assert gap["assessment_status"] == ("scored" if dimension["status"] == "scored" else "insufficient_data")
        assert gap["score"] == dimension["score"]
