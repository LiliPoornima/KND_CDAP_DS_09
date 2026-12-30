from __future__ import annotations

import pytest

from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.assessment import (
    DIMENSION_FEATURES,
    MINIMUM_VALID_INDICATORS,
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
from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.pipeline_common import (
    ResearchDataBlocked,
    require_route_validated_responses,
)


def answered(code: int) -> Response:
    return Response(ResponseState.ANSWERED, code)


def not_asked() -> Response:
    return Response(ResponseState.NOT_ASKED)


def all_answered(code: int = 1) -> dict[str, Response]:
    responses = {
        variable: answered(code)
        for variables in DIMENSION_FEATURES.values()
        for variable in variables
        if variable not in ("saved", "internet_use")
    }
    responses.update(
        {
            "con24": answered(1),
            "con25": not_asked(),
            "wp19480_r": answered(1),
            "fin17a": answered(1),
            "fin17b": answered(1),
            "fin17c": answered(1),
            "fin17f": answered(1),
            "fin18": not_asked(),
            "fin24": answered(1),
            "fin24a": answered(3),
            "fin24b": answered(4),
        }
    )
    return responses


def test_response_codes_preserve_dont_know_refused_and_missing() -> None:
    assert response_from_code("con1", 3) == Response(ResponseState.DONT_KNOW, 3)
    assert response_from_code("fin2", 4) == Response(ResponseState.REFUSED, 4)
    assert response_from_code("con1", None) == Response(ResponseState.MISSING)
    assert Response(ResponseState.NOT_ASKED) != Response(ResponseState.NOT_APPLICABLE)
    invalid_state_code = {
        "con1": Response(ResponseState.ANSWERED, 3),
    }
    assert any(
        issue.code == "STATE_CODE_MISMATCH"
        for issue in validate_routing(invalid_state_code)
    )
    for variable, domain in {
        "con1": (1, 2, 3, 4),
        "con9": (1, 2, 8, 9),
        "con12": (1, 2, 3, 4, 7, 8, 9),
        "con24": (1, 2, 3, 4),
        "con25": (1, 2, 8, 9),
        "fin1": (1, 2, 3, 4),
        "fin2": (1, 2, 3, 4),
        "wp19480_r": (1, 2, 3, 4),
        "fin25e2": (1, 2, 3, 4),
        "fin26a": (1, 2, 3, 4),
        "fin26b": (1, 2, 3, 4),
        "con18": (1, 2, 8, 9),
        "con19": (1, 2, 8, 9),
        "con21": (1, 2, 8, 9),
        "con23": (1, 2, 8, 9),
        "fin17a": (1, 2, 3, 4),
        "fin17b": (1, 2, 3, 4),
        "fin17c": (1, 2, 3, 4),
        "fin17f": (1, 2, 3, 4),
        "fin18": (1, 2, 3, 4),
        "fin24": (1, 2, 3, 4, 5, 6, 7, 8, 9),
        "fin24a": (1, 2, 3, 4, 5),
        "fin24b": (1, 2, 3, 4, 5, 6),
    }.items():
        for code in domain:
            response_from_code(variable, code)


def test_all_scoring_mappings_and_reverse_coded_items() -> None:
    expected = {
        "con1": {1: 1.0, 2: 0.0},
        "con9": {1: 1.0, 2: 0.0},
        "con12": {1: 1.0, 2: 0.75, 3: 0.5, 4: 0.25, 7: 0.0},
        "fin1": {1: 1.0, 2: 0.0},
        "fin2": {1: 1.0, 2: 0.0},
        "fin25e2": {1: 1.0, 2: 0.0},
        "fin26a": {1: 1.0, 2: 0.0},
        "fin26b": {1: 1.0, 2: 0.0},
        "con18": {1: 1.0, 2: 0.0},
        "con19": {1: 1.0, 2: 0.0},
        "con21": {1: 0.0, 2: 1.0},
        "con23": {1: 0.0, 2: 1.0},
        "saved": {0: 0.0, 1: 1.0},
        "fin24a": {1: 0.0, 2: 0.5, 3: 1.0},
        "fin24b": {1: 0.0, 2: 1 / 3, 3: 2 / 3, 4: 1.0},
    }
    assert RESPONSE_MAPPINGS == expected
    assert RESPONSE_MAPPINGS["con21"] == {1: 0.0, 2: 1.0}
    assert RESPONSE_MAPPINGS["con23"] == {1: 0.0, 2: 1.0}


def test_internet_use_requires_source_responses_and_preserves_non_substantive_states() -> None:
    assert derive_internet_use({"con24": answered(1), "con25": not_asked()}) == 1.0
    assert derive_internet_use({"con24": answered(2), "con25": answered(1)}) == 1.0
    assert derive_internet_use({"con24": answered(2), "con25": answered(2)}) == 0.0
    assert derive_internet_use(
        {"con24": response_from_code("con24", 3), "con25": answered(2)}
    ) == 0.0
    assert derive_internet_use(
        {"con24": answered(2), "con25": response_from_code("con25", 8)}
    ) is None
    assert derive_internet_use({"con24": answered(2), "con25": Response(ResponseState.MISSING)}) is None


def test_conditional_routes_cover_phone_lock_fin17_and_digital_usage() -> None:
    responses = all_answered()
    responses["con18"] = answered(2)
    responses["con19"] = not_asked()
    responses["fin17a"] = answered(2)
    responses["fin17b"] = answered(2)
    responses["fin17c"] = answered(2)
    responses["fin17f"] = not_asked()
    responses["fin18"] = answered(2)
    assert validate_routing(responses) == []

    responses["con19"] = answered(1)
    responses["fin17f"] = answered(2)
    responses["fin25e2"] = not_asked()
    responses["fin26a"] = not_asked()
    responses["fin26b"] = not_asked()
    codes = {
        issue.code
        for issue in validate_routing(responses)
    }
    assert "OUT_OF_ROUTE_RESPONSE" in codes
    scores, statuses, _ = compute_dimension_scores(responses)
    assert scores["Digital Financial Usage"] is None
    assert statuses["Digital Financial Usage"] == "INSUFFICIENT_VALID_INDICATORS"


def test_wp19480_r_is_the_direct_usage_and_fin17b_route_parent() -> None:
    responses = all_answered()
    responses["fin1"] = answered(2)
    responses["fin2"] = answered(2)
    responses["wp19480_r"] = answered(1)
    assert validate_routing(responses) == []

    responses["wp19480_r"] = answered(2)
    responses["fin25e2"] = not_asked()
    responses["fin26a"] = not_asked()
    responses["fin26b"] = not_asked()
    responses["fin17a"] = answered(2)
    responses["fin17b"] = not_asked()
    responses["fin17c"] = answered(2)
    responses["fin17f"] = not_asked()
    responses["fin18"] = answered(2)
    assert validate_routing(responses) == []


def test_con19_requires_con18_yes_and_fin17f_requires_fin17a_or_fin17b_yes() -> None:
    responses = all_answered()
    responses["con18"] = answered(2)
    responses["con19"] = answered(1)
    responses["fin17a"] = answered(2)
    responses["fin17b"] = answered(2)
    responses["fin17f"] = answered(2)
    codes_by_variable = {
        issue.variable: issue.code
        for issue in validate_routing(
            responses
        )
    }
    assert codes_by_variable["con19"] == "OUT_OF_ROUTE_RESPONSE"
    assert codes_by_variable["fin17f"] == "OUT_OF_ROUTE_RESPONSE"


def test_non_substantive_parent_answers_leave_conditional_route_unresolved() -> None:
    responses = all_answered()
    responses["con1"] = response_from_code("con1", 3)
    codes_by_variable = {
        issue.variable: issue.code
        for issue in validate_routing(
            responses
        )
    }
    assert codes_by_variable["con18"] == "ROUTE_PARENT_UNRESOLVED"
    assert codes_by_variable["con12"] == "ROUTE_PARENT_UNRESOLVED"
    assert "OUT_OF_ROUTE_RESPONSE" not in codes_by_variable.values()

    responses = all_answered()
    responses["fin17a"] = response_from_code("fin17a", 3)
    responses["fin17b"] = answered(2)
    responses["fin17c"] = answered(2)
    responses["fin17f"] = not_asked()
    responses["fin18"] = answered(2)
    codes_by_variable = {
        issue.variable: issue.code
        for issue in validate_routing(responses)
    }
    assert codes_by_variable["fin18"] == "ROUTE_PARENT_UNRESOLVED"


def test_fin24a_route_is_conditional_on_possible_source() -> None:
    responses = all_answered()
    responses["fin24"] = answered(7)
    responses["fin24a"] = answered(2)
    assert any(
        issue.variable == "fin24a" and issue.code == "OUT_OF_ROUTE_RESPONSE"
        for issue in validate_routing(responses)
    )
    responses["fin24a"] = not_asked()
    assert not any(issue.variable == "fin24a" for issue in validate_routing(responses))


def test_saved_requires_complete_route_and_never_infers_no_from_unknown() -> None:
    positive = {
        "fin17a": answered(1),
        "fin17b": not_asked(),
        "fin17c": answered(2),
        "fin17f": answered(2),
        "fin18": not_asked(),
        "wp19480_r": answered(2),
    }
    assert derive_saved(positive) == 1.0

    negative = {
        "fin17a": answered(2),
        "fin17b": not_asked(),
        "fin17c": answered(2),
        "fin17f": not_asked(),
        "fin18": answered(2),
        "wp19480_r": answered(2),
    }
    assert derive_saved(negative) == 0.0

    unknown = dict(negative)
    unknown["fin17a"] = response_from_code("fin17a", 3)
    assert derive_saved(unknown) is None

    missing_route = dict(negative)
    missing_route["wp19480_r"] = Response(ResponseState.MISSING)
    assert derive_saved(missing_route) is None


def test_minimum_indicators_and_unavailable_dimension_scores() -> None:
    responses = all_answered()
    responses["fin1"] = Response(ResponseState.MISSING)
    scores, statuses, counts = compute_dimension_scores(
        responses
    )
    assert MINIMUM_VALID_INDICATORS == 2
    assert scores["Financial Access"] is None
    assert statuses["Financial Access"] == "INSUFFICIENT_VALID_INDICATORS"
    assert counts["Financial Access"] == 1


def test_complete_score_vector_is_required_for_profile_and_outputs() -> None:
    responses = all_answered()
    responses["fin1"] = Response(ResponseState.MISSING)
    calls: list[str] = []
    model = ModelArtifact("VALIDATED", VERSION, SCORE_CONTRACT_VERSION, lambda _: "P1")
    response = build_assessment_response(responses, {"case_id": "case-1"}, model=model)
    assert response["profile"] is None
    assert response["profile_unavailable_reason"] == "ALL_FIVE_DIMENSIONS_REQUIRED"
    assert response["shap"] is None
    assert response["gaps"] is None
    assert calls == []


def test_profile_and_shap_require_new_validated_model_artifacts() -> None:
    responses = all_answered()
    model = ModelArtifact("VALIDATED", VERSION, SCORE_CONTRACT_VERSION, lambda _: "P2")
    responses["wp19480_r"] = Response(ResponseState.MISSING)
    unverified_route_response = build_assessment_response(
        responses,
        {"case_id": "case-1"},
        model=model,
    )
    assert unverified_route_response["profile"] is None
    assert unverified_route_response["profile_unavailable_reason"] == "SOURCE_ROUTE_VALIDATION_FAILED"
    responses["wp19480_r"] = answered(1)

    mismatched_surrogate = SurrogateArtifact(
        "VALIDATED",
        VERSION,
        SCORE_CONTRACT_VERSION,
        "old-model",
        lambda _: [{"feature": "fin2", "value": 0.1}],
    )
    response = build_assessment_response(
        responses,
        {"case_id": "case-1"},
        model=model,
        surrogate=mismatched_surrogate,
    )
    assert response["profile"] == "P2"
    assert response["shap"] is None
    assert response["shap_unavailable_reason"] == "NEW_VALIDATED_SURROGATE_REQUIRED"

    valid_surrogate = SurrogateArtifact(
        "VALIDATED",
        VERSION,
        SCORE_CONTRACT_VERSION,
        VERSION,
        lambda _: [{"feature": "fin2", "value": 0.1}],
    )
    response = build_assessment_response(
        responses,
        {"case_id": "case-1"},
        model=model,
        surrogate=valid_surrogate,
    )
    assert response["shap"] == [{"feature": "fin2", "value": 0.1}]


def test_recommendations_require_matching_validated_scoring_contract() -> None:
    responses = all_answered()
    model = ModelArtifact("VALIDATED", VERSION, SCORE_CONTRACT_VERSION, lambda _: "P1")
    recommendations = RecommendationArtifact(
        "VALIDATED",
        VERSION,
        SCORE_CONTRACT_VERSION,
        {dimension: 0.75 for dimension in DIMENSION_FEATURES},
        lambda dimension: [{"dimension": dimension, "text": "approved reference"}],
    )
    response = build_assessment_response(
        responses,
        {"case_id": "case-1"},
        model=model,
        recommendation_reference=recommendations,
    )
    assert response["gaps"] == ["Digital Safety"]
    assert response["recommendations"] == {
        "Digital Safety": [{"dimension": "Digital Safety", "text": "approved reference"}]
    }
    assert response["recommendations_unavailable_reason"] is None

    stale_recommendations = RecommendationArtifact(
        "VALIDATED",
        "legacy-version",
        SCORE_CONTRACT_VERSION,
        {dimension: 0.5 for dimension in DIMENSION_FEATURES},
        lambda dimension: [{"dimension": dimension}],
    )
    response = build_assessment_response(
        responses,
        {"case_id": "case-1"},
        model=model,
        recommendation_reference=stale_recommendations,
    )
    assert response["gaps"] is None
    assert response["recommendations"] is None


def test_feature_pipeline_blocks_without_route_validated_response_data(tmp_path) -> None:
    with pytest.raises(ResearchDataBlocked, match="No response-state-complete"):
        require_route_validated_responses(tmp_path / "missing-responses.csv")
