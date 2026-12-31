from __future__ import annotations

import importlib
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.assessment import (
    DIMENSIONS,
    MINIMUM_VALID_INDICATORS,
    QUESTION_CODE_DOMAINS,
    RESPONSE_MAPPINGS,
    SCORE_CONTRACT_VERSION,
    VERSION,
    ModelArtifact,
    RecommendationArtifact,
    Response,
    ResponseState,
    SurrogateArtifact,
    build_assessment_response,
    compute_dimension_scores,
    derive_internet_use,
    derive_saved,
    response_from_code,
    validate_routing,
)
from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.pipeline_common import (
    DATASET_FILE,
    REPORT_DIR,
    require_dataset,
)


def answered(code: int) -> Response:
    return Response(ResponseState.ANSWERED, code)


def skipped() -> Response:
    return Response(ResponseState.NOT_ASKED)


def valid_responses() -> dict[str, Response]:
    return {
        "con1": answered(1),
        "con9": answered(1),
        "con12": answered(1),
        "con18": answered(1),
        "con19": answered(1),
        "con21": answered(2),
        "con23": answered(2),
        "con24": answered(1),
        "con25": skipped(),
        "account_fin": answered(1),
        "fin1": answered(1),
        "fin2": answered(1),
        "wp19480_r": answered(1),
        "fin25e2": answered(1),
        "fin26a": answered(1),
        "fin26b": answered(1),
        "fin17a": answered(1),
        "fin17b": answered(1),
        "fin17c": answered(2),
        "fin17f": answered(1),
        "fin18": skipped(),
        "fin24": answered(1),
        "fin24a": answered(3),
        "fin24b": answered(4),
    }


def test_response_states_and_all_question_code_domains() -> None:
    assert response_from_code("con1", 3) == Response(ResponseState.DONT_KNOW, 3)
    assert response_from_code("fin2", 4) == Response(ResponseState.REFUSED, 4)
    assert response_from_code("con1", None) == Response(ResponseState.MISSING)
    assert Response(ResponseState.NOT_APPLICABLE) != skipped()
    for variable, domain in QUESTION_CODE_DOMAINS.items():
        for code in domain:
            assert response_from_code(variable, code).source_code == code
    with pytest.raises(ValueError):
        response_from_code("fin2", 8)


def test_all_mappings_and_reverse_coded_items() -> None:
    assert RESPONSE_MAPPINGS["con21"] == {1: 0.0, 2: 1.0}
    assert RESPONSE_MAPPINGS["con23"] == {1: 0.0, 2: 1.0}
    assert RESPONSE_MAPPINGS["fin24b"] == {
        1: 0.0,
        2: 1 / 3,
        3: 2 / 3,
        4: 1.0,
    }
    module = importlib.import_module(
        "scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.12_build_feature_selected_dataset"
    )
    for variable, mapping in RESPONSE_MAPPINGS.items():
        if variable in {"internet_use", "saved"}:
            continue
        for source_code, expected in mapping.items():
            assert module._mapped(pd.Series([source_code]), mapping).iloc[0] == expected


def test_raw_response_states_preserve_dk_refusal_and_proven_routed_skips() -> None:
    module = importlib.import_module(
        "scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.12_build_feature_selected_dataset"
    )
    source = {
        "con1": [1, 2],
        "con9": [8, None],
        "con12": [8, None],
        "con18": [1, None],
        "con19": [2, None],
        "con21": [9, None],
        "con23": [8, 2],
        "con24": [3, 1],
        "con25": [1, None],
        "account_fin": [0, 1],
        "fin2": [3, 4],
        "fin25e2": [3, 4],
        "fin26a": [1, 2],
        "fin26b": [2, 1],
        "fin17a": [3, 4],
        "fin17b": [3, None],
        "fin17c": [2, 1],
        "fin17f": [4, None],
        "fin18": [2, None],
        "saved": [0, 1],
        "fin24": [8, 7],
        "fin24a": [4, None],
        "fin24b": [5, 6],
    }
    states = module._response_states(pd.DataFrame(source))
    assert states.loc[0, "state_con9"] == "DONT_KNOW"
    assert states.loc[0, "state_con21"] == "REFUSED"
    assert states.loc[1, "state_con9"] == "NOT_ASKED"
    assert states.loc[1, "state_con18"] == "NOT_ASKED"
    assert states.loc[0, "state_con25"] == "ANSWERED"
    assert states.loc[1, "state_con25"] == "NOT_ASKED"
    assert states.loc[0, "state_fin24"] == "DONT_KNOW"
    assert states.loc[1, "state_fin24a"] == "NOT_ASKED"


def test_internet_use_strictly_uses_con24_yes_or_con24_no_route() -> None:
    assert derive_internet_use({"con24": answered(1), "con25": skipped()}) == 1.0
    assert derive_internet_use({"con24": answered(2), "con25": answered(1)}) == 1.0
    assert derive_internet_use({"con24": answered(2), "con25": answered(2)}) == 0.0
    assert derive_internet_use(
        {"con24": response_from_code("con24", 3), "con25": answered(2)}
    ) is None
    assert derive_internet_use(
        {"con24": response_from_code("con24", 4), "con25": answered(1)}
    ) is None
    assert derive_internet_use(
        {"con24": answered(2), "con25": response_from_code("con25", 8)}
    ) is None
    assert derive_internet_use(
        {"con24": answered(2), "con25": Response(ResponseState.MISSING)}
    ) is None


def test_conditional_routes_for_phone_usage_savings_and_fin24a() -> None:
    responses = valid_responses()
    assert validate_routing(responses, m24_mobile_money_available=True) == []

    responses["con18"] = answered(2)
    responses["con19"] = answered(1)
    responses["fin24"] = answered(7)
    responses["fin24a"] = answered(2)
    issue_pairs = {
        (issue.code, issue.variable)
        for issue in validate_routing(
            responses, m24_mobile_money_available=True
        )
    }
    assert ("OUT_OF_ROUTE_RESPONSE", "con19") in issue_pairs
    assert ("OUT_OF_ROUTE_RESPONSE", "fin24a") in issue_pairs

    con25_missing = valid_responses()
    con25_missing["con24"] = answered(2)
    con25_missing["con25"] = Response(ResponseState.MISSING)
    assert ("ROUTE_RESPONSE_MISSING", "con25") in {
        (issue.code, issue.variable)
        for issue in validate_routing(con25_missing, m24_mobile_money_available=True)
    }

    responses = valid_responses()
    responses["fin1"] = answered(2)
    responses["fin2"] = answered(2)
    responses["wp19480_r"] = answered(2)
    responses["fin25e2"] = skipped()
    responses["fin26a"] = skipped()
    responses["fin26b"] = skipped()
    responses["fin17b"] = skipped()
    responses["fin17a"] = answered(2)
    responses["fin17c"] = answered(2)
    responses["fin17f"] = skipped()
    responses["fin18"] = answered(2)
    assert validate_routing(responses, m24_mobile_money_available=True) == []

    m24_unknown = valid_responses()
    assert ("ROUTE_PARENT_UNRESOLVED", "fin17b") in {
        (issue.code, issue.variable) for issue in validate_routing(m24_unknown)
    }
    assert derive_saved(m24_unknown) is None

    m24_unavailable = valid_responses()
    m24_unavailable["wp19480_r"] = answered(2)
    m24_unavailable["fin17b"] = skipped()
    assert validate_routing(
        m24_unavailable, m24_mobile_money_available=False
    ) == []
    m24_conflict = valid_responses()
    assert ("M24_WP19480_CONFLICT", "wp19480_r") in {
        (issue.code, issue.variable)
        for issue in validate_routing(
            m24_conflict, m24_mobile_money_available=False
        )
    }


def test_saved_derivation_never_treats_unknown_as_no() -> None:
    responses = valid_responses()
    assert derive_saved(responses, m24_mobile_money_available=True) == 1.0

    negative = valid_responses()
    negative.update(
        {
            "wp19480_r": answered(2),
            "fin17a": answered(2),
            "fin17b": skipped(),
            "fin17c": answered(2),
            "fin17f": skipped(),
            "fin18": answered(2),
        }
    )
    assert derive_saved(negative, m24_mobile_money_available=True) == 0.0
    negative["fin17c"] = response_from_code("fin17c", 3)
    assert derive_saved(negative, m24_mobile_money_available=True) is None


def test_minimum_one_indicator_and_incomplete_dimension_scores() -> None:
    assert MINIMUM_VALID_INDICATORS == 1
    responses = {
        "con1": answered(1),
        "account_fin": answered(0),
        "fin1": answered(1),
        "wp19480_r": answered(2),
        "fin25e2": answered(2),
        "con21": answered(1),
        "fin24b": answered(4),
    }
    scores, counts = compute_dimension_scores(
        responses, m24_mobile_money_available=True
    )
    assert all(value is not None for value in scores.values())
    assert counts == {dimension: 1 for dimension in DIMENSIONS}
    assert scores["Digital Safety"] == 0.0
    assert scores["Financial Resilience"] == 1.0

    unresolved_usage, unresolved_counts = compute_dimension_scores(
        {"fin25e2": answered(1)}, m24_mobile_money_available=True
    )
    assert unresolved_usage["Digital Financial Usage"] is None
    assert unresolved_counts["Digital Financial Usage"] == 0

    out_of_route = valid_responses()
    out_of_route["con1"] = answered(2)
    out_of_route["con9"] = answered(1)
    out_of_route["con12"] = skipped()
    out_of_route["con24"] = Response(ResponseState.MISSING)
    out_of_route["con25"] = Response(ResponseState.MISSING)
    rescored, rescored_counts = compute_dimension_scores(
        out_of_route, m24_mobile_money_available=True
    )
    assert rescored["Digital Connectivity"] == 0.0
    assert rescored_counts["Digital Connectivity"] == 1

    incomplete, incomplete_counts = compute_dimension_scores({})
    assert all(value is None for value in incomplete.values())
    assert all(value == 0 for value in incomplete_counts.values())
    incomplete_response = build_assessment_response({}, {"case_id": "incomplete"})
    assert set(incomplete_response["dimension_status"].values()) == {
        "INSUFFICIENT_VALID_INDICATORS"
    }
    model = ModelArtifact(
        "VALIDATED",
        VERSION,
        SCORE_CONTRACT_VERSION,
        lambda scores: "cluster-a",
    )
    incomplete_profile = build_assessment_response(
        {},
        {"case_id": "incomplete"},
        model=model,
        m24_mobile_money_available=True,
    )
    assert incomplete_profile["profile"] is None
    assert incomplete_profile["profile_unavailable_reason"] == "ALL_FIVE_DIMENSIONS_REQUIRED"


def test_profile_shap_and_recommendations_are_version_gated() -> None:
    responses = valid_responses()
    assert validate_routing(responses, m24_mobile_money_available=True) == []
    no_model = build_assessment_response(
        responses,
        {"case_id": "case-123"},
        m24_mobile_money_available=True,
    )
    assert no_model["case_context"] == {"case_id": "case-123"}
    assert no_model["profile"] is None
    assert no_model["profile_unavailable_reason"] == "NEW_VALIDATED_KMEANS_ARTIFACT_REQUIRED"

    model = ModelArtifact(
        "VALIDATED",
        VERSION,
        SCORE_CONTRACT_VERSION,
        lambda scores: "cluster-a",
    )
    surrogate = SurrogateArtifact(
        "VALIDATED",
        VERSION,
        SCORE_CONTRACT_VERSION,
        VERSION,
        lambda scores: [{"feature": "Digital Safety", "value": 0.1}],
    )
    recommendations = RecommendationArtifact(
        "VALIDATED",
        VERSION,
        SCORE_CONTRACT_VERSION,
        lambda scores: [{"dimension": "Digital Safety", "action": "review"}],
    )
    result = build_assessment_response(
        responses,
        {"case_id": "case-123"},
        model,
        surrogate,
        recommendations,
        m24_mobile_money_available=True,
    )
    assert result["profile"] == "cluster-a"
    assert result["response_states"]["con1"] == {
        "state": "ANSWERED",
        "source_code": 1,
    }
    assert all(status == "AVAILABLE" for status in result["dimension_status"].values())
    assert result["shap"] == [{"feature": "Digital Safety", "value": 0.1}]
    assert result["gaps"] == [
        {"dimension": dimension, "gap": 0.0}
        for dimension in DIMENSIONS
    ]
    assert result["recommendations"][0]["dimension"] == "Digital Safety"

    old_surrogate = SurrogateArtifact(
        "VALIDATED",
        "legacy-version",
        SCORE_CONTRACT_VERSION,
        "legacy-version",
        lambda scores: [{"feature": "old"}],
    )
    mismatched = build_assessment_response(
        responses,
        {"case_id": "case-123"},
        model,
        old_surrogate,
        recommendations,
        m24_mobile_money_available=True,
    )
    assert mismatched["profile"] == "cluster-a"
    assert mismatched["shap"] is None


def test_profile_is_suppressed_when_a_route_is_invalid() -> None:
    responses = valid_responses()
    responses["con18"] = answered(2)
    responses["con19"] = answered(1)
    model = ModelArtifact(
        "VALIDATED",
        VERSION,
        SCORE_CONTRACT_VERSION,
        lambda scores: "cluster-a",
    )
    result = build_assessment_response(
        responses,
        {"case_id": "x"},
        model=model,
        m24_mobile_money_available=True,
    )
    assert result["profile"] is None
    assert result["profile_unavailable_reason"] == "SOURCE_ROUTE_VALIDATION_FAILED"


def test_stage12_reproduces_cohort_and_separate_api_schemas_parse() -> None:
    frame = require_dataset()
    assert DATASET_FILE.is_file()
    assert len(frame) == 44_116
    assert frame["economycode"].nunique() == 75
    assert frame[list(DIMENSIONS)].notna().all().all()
    assert "source_con1" in frame
    assert "state_con1" in frame
    assert "state_internet_use" in frame
    assert "state_fin17a" in frame
    assert (REPORT_DIR / "12_feature_register.csv").is_file()
    for schema_name in ("contract_request.schema.json", "contract_response.schema.json"):
        schema_path = (
            Path(__file__).resolve().parents[2]
            / "scripts"
            / "financial_inclusion"
            / "component02_direct_source_kmeans_stage2oai_accountproxy_v1"
            / schema_name
        )
        assert json.loads(schema_path.read_text(encoding="utf-8"))
