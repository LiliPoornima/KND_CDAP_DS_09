"""Fail-closed assessment contract for the account-proxy score version."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Callable, Mapping, Sequence

from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.pipeline_common import (
    DIMENSIONS,
    MINIMUM_VALID_INDICATORS,
    PIPELINE_NAME,
    RESPONSE_MAPPINGS,
    SCORE_CONTRACT_VERSION,
)

VERSION = PIPELINE_NAME


class ResponseState(str, Enum):
    ANSWERED = "ANSWERED"
    MISSING = "MISSING"
    NOT_ASKED = "NOT_ASKED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    DONT_KNOW = "DON'T_KNOW"
    REFUSED = "REFUSED"


@dataclass(frozen=True)
class Response:
    state: ResponseState
    source_code: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.state, ResponseState):
            raise ValueError("state must be a ResponseState")
        if self.state in {
            ResponseState.ANSWERED,
            ResponseState.DONT_KNOW,
            ResponseState.REFUSED,
        }:
            if self.source_code is None:
                raise ValueError(f"{self.state.value} requires its source code")
        elif self.source_code is not None:
            raise ValueError(f"{self.state.value} must not carry a source code")


@dataclass(frozen=True)
class RouteIssue:
    code: str
    variable: str


@dataclass(frozen=True)
class ModelArtifact:
    validation_status: str
    version: str
    score_contract_version: str
    predict_profile: Callable[[Mapping[str, float]], str] | None


@dataclass(frozen=True)
class SurrogateArtifact:
    validation_status: str
    version: str
    score_contract_version: str
    source_model_version: str
    explain: Callable[[Mapping[str, float]], Sequence[Mapping[str, object]]] | None


@dataclass(frozen=True)
class RecommendationArtifact:
    validation_status: str
    version: str
    score_contract_version: str
    recommend: Callable[[Mapping[str, float]], Sequence[Mapping[str, object]]] | None


QUESTION_CODE_DOMAINS: dict[str, tuple[int, ...]] = {
    "con1": (1, 2, 3, 4),
    "con9": (1, 2, 8, 9),
    "con12": (1, 2, 3, 4, 7, 8, 9),
    "con18": (1, 2, 8, 9),
    "con19": (1, 2, 8, 9),
    "con21": (1, 2, 8, 9),
    "con23": (1, 2, 8, 9),
    "con24": (1, 2, 3, 4),
    "con25": (1, 2, 8, 9),
    "account_fin": (0, 1),
    "fin1": (1, 2, 3, 4),
    "fin2": (1, 2, 3, 4),
    "wp19480_r": (1, 2, 3, 4),
    "fin25e2": (1, 2, 3, 4),
    "fin26a": (1, 2, 3, 4),
    "fin26b": (1, 2, 3, 4),
    "fin17a": (1, 2, 3, 4),
    "fin17b": (1, 2, 3, 4),
    "fin17c": (1, 2, 3, 4),
    "fin17f": (1, 2, 3, 4),
    "fin18": (1, 2, 3, 4),
    "fin24": (1, 2, 3, 4, 5, 6, 7, 8, 9),
    "fin24a": (1, 2, 3, 4, 5),
    "fin24b": (1, 2, 3, 4, 5, 6),
}

_DK_CODES = {
    "con1": 3,
    "con9": 8,
    "con12": 8,
    "con18": 8,
    "con19": 8,
    "con21": 8,
    "con23": 8,
    "con24": 3,
    "con25": 8,
    "account_fin": None,
    "fin1": 3,
    "fin2": 3,
    "wp19480_r": 3,
    "fin25e2": 3,
    "fin26a": 3,
    "fin26b": 3,
    "fin17a": 3,
    "fin17b": 3,
    "fin17c": 3,
    "fin17f": 3,
    "fin18": 3,
    "fin24": 8,
    "fin24a": 4,
    "fin24b": 5,
}
_REFUSED_CODES = {
    "con1": 4,
    "con9": 9,
    "con12": 9,
    "con18": 9,
    "con19": 9,
    "con21": 9,
    "con23": 9,
    "con24": 4,
    "con25": 9,
    "account_fin": None,
    "fin1": 4,
    "fin2": 4,
    "wp19480_r": 4,
    "fin25e2": 4,
    "fin26a": 4,
    "fin26b": 4,
    "fin17a": 4,
    "fin17b": 4,
    "fin17c": 4,
    "fin17f": 4,
    "fin18": 4,
    "fin24": 9,
    "fin24a": 5,
    "fin24b": 6,
}


def response_from_code(variable: str, code: int | None) -> Response:
    if variable not in QUESTION_CODE_DOMAINS:
        raise ValueError(f"Unknown source variable: {variable}")
    if code is None:
        return Response(ResponseState.MISSING)
    if code not in QUESTION_CODE_DOMAINS[variable]:
        raise ValueError(f"Invalid response code {code} for {variable}")
    if code == _DK_CODES[variable]:
        return Response(ResponseState.DONT_KNOW, code)
    if code == _REFUSED_CODES[variable]:
        return Response(ResponseState.REFUSED, code)
    return Response(ResponseState.ANSWERED, code)


def _get(responses: Mapping[str, Response], variable: str) -> Response:
    return responses.get(variable, Response(ResponseState.MISSING))


def _yes(responses: Mapping[str, Response], variable: str) -> bool | None:
    response = _get(responses, variable)
    if response.state is ResponseState.ANSWERED:
        return response.source_code == 1
    return None


def _check_route(
    responses: Mapping[str, Response],
    variable: str,
    eligible: bool | None,
    issues: list[RouteIssue],
) -> None:
    state = _get(responses, variable).state
    skipped = {ResponseState.NOT_ASKED, ResponseState.NOT_APPLICABLE}
    if eligible is True and state in skipped:
        issues.append(RouteIssue("ROUTE_REQUIRED_BUT_SKIPPED", variable))
    elif eligible is True and state is ResponseState.MISSING:
        issues.append(RouteIssue("ROUTE_RESPONSE_MISSING", variable))
    elif eligible is False and state not in skipped:
        issues.append(RouteIssue("OUT_OF_ROUTE_RESPONSE", variable))
    elif eligible is None:
        issues.append(RouteIssue("ROUTE_PARENT_UNRESOLVED", variable))


def validate_routing(
    responses: Mapping[str, Response],
    m24_mobile_money_available: bool | None = None,
) -> list[RouteIssue]:
    issues: list[RouteIssue] = []
    for variable, response in responses.items():
        if variable not in QUESTION_CODE_DOMAINS:
            issues.append(RouteIssue("UNKNOWN_SOURCE_VARIABLE", variable))
            continue
        domain = QUESTION_CODE_DOMAINS[variable]
        if response.state in {
            ResponseState.MISSING,
            ResponseState.NOT_ASKED,
            ResponseState.NOT_APPLICABLE,
        }:
            continue
        code = response.source_code
        if code not in domain:
            issues.append(RouteIssue("INVALID_RESPONSE_CODE", variable))
        elif response.state is ResponseState.DONT_KNOW and code != _DK_CODES[variable]:
            issues.append(RouteIssue("STATE_CODE_MISMATCH", variable))
        elif response.state is ResponseState.REFUSED and code != _REFUSED_CODES[variable]:
            issues.append(RouteIssue("STATE_CODE_MISMATCH", variable))
        elif response.state is ResponseState.ANSWERED and code in {
            _DK_CODES[variable],
            _REFUSED_CODES[variable],
        }:
            issues.append(RouteIssue("STATE_CODE_MISMATCH", variable))

    phone_owner = _yes(responses, "con1")
    for variable in ("con9", "con12", "con18", "con21"):
        _check_route(responses, variable, phone_owner, issues)
    _check_route(responses, "con19", _yes(responses, "con18"), issues)
    con24_code = _get(responses, "con24")
    con25_eligible = (
        con24_code.source_code in {2, 3, 4}
        if con24_code.state is ResponseState.ANSWERED
        else None
    )
    _check_route(responses, "con25", con25_eligible, issues)

    fin1_yes = _yes(responses, "fin1")
    fin2_yes = _yes(responses, "fin2")
    mobile_money_yes = _yes(responses, "wp19480_r")
    if True in (fin1_yes, fin2_yes, mobile_money_yes):
        usage_eligible: bool | None = True
    elif fin1_yes is False and fin2_yes is False and mobile_money_yes is False:
        usage_eligible = False
    else:
        usage_eligible = None
    for variable in ("fin25e2", "fin26a", "fin26b"):
        _check_route(responses, variable, usage_eligible, issues)

    fin17a_yes = _yes(responses, "fin17a")
    fin17b_response = _get(responses, "fin17b")
    fin17b_eligible = (
        False
        if m24_mobile_money_available is False or mobile_money_yes is False
        else True
        if mobile_money_yes is True and m24_mobile_money_available is True
        else _yes(responses, "wp19480_r")
        if m24_mobile_money_available is not None
        else None
    )
    if mobile_money_yes is True and m24_mobile_money_available is False:
        issues.append(RouteIssue("M24_WP19480_CONFLICT", "wp19480_r"))
    fin17b_yes = (
        False
        if (mobile_money_yes is False or m24_mobile_money_available is False)
        and fin17b_response.state
        in {ResponseState.NOT_ASKED, ResponseState.NOT_APPLICABLE}
        else _yes(responses, "fin17b")
    )
    _check_route(responses, "fin17b", fin17b_eligible, issues)
    fin17f_eligible = (
        True
        if fin17a_yes is True or fin17b_yes is True
        else False
        if fin17a_yes is False and fin17b_yes is False
        else None
    )
    _check_route(responses, "fin17f", fin17f_eligible, issues)

    prior_savings = ("fin17a", "fin17b", "fin17c", "fin17f")
    prior_yes = any(_yes(responses, variable) is True for variable in prior_savings)
    prior_unknown = any(
        _yes(responses, variable) is None
        and _get(responses, variable).state
        not in {ResponseState.NOT_ASKED, ResponseState.NOT_APPLICABLE}
        for variable in prior_savings
    )
    _check_route(
        responses,
        "fin18",
        False if prior_yes else None if prior_unknown else True,
        issues,
    )

    fin24 = _get(responses, "fin24")
    fin24a_eligible = (
        fin24.source_code in {1, 2, 3, 4, 5, 6}
        if fin24.state is ResponseState.ANSWERED
        else None
    )
    _check_route(responses, "fin24a", fin24a_eligible, issues)
    return issues


def derive_internet_use(responses: Mapping[str, Response]) -> float | None:
    con24 = _get(responses, "con24")
    con25 = _get(responses, "con25")
    if con24.state is not ResponseState.ANSWERED:
        return None
    if con24.source_code == 1:
        return 1.0 if con25.state in {ResponseState.NOT_ASKED, ResponseState.NOT_APPLICABLE} else None
    if con24.source_code != 2 or con25.state is not ResponseState.ANSWERED:
        return None
    if con25.source_code == 1:
        return 1.0
    if con25.source_code == 2:
        return 0.0
    return None


def derive_saved(
    responses: Mapping[str, Response],
    m24_mobile_money_available: bool | None = None,
) -> float | None:
    savings_items = {"fin17b", "fin17f", "fin18", "wp19480_r"}
    if any(
        issue.variable in savings_items
        for issue in validate_routing(responses, m24_mobile_money_available)
    ):
        return None
    source_items = ("fin17a", "fin17b", "fin17c", "fin17f", "fin18")
    values = [_get(responses, variable) for variable in source_items]
    if any(
        value.state is ResponseState.ANSWERED and value.source_code == 1
        for value in values
    ):
        return 1.0
    if _get(responses, "fin17a") != Response(ResponseState.ANSWERED, 2):
        return None
    if _get(responses, "fin17c") != Response(ResponseState.ANSWERED, 2):
        return None
    if m24_mobile_money_available is None:
        return None
    mobile_money_yes = _yes(responses, "wp19480_r")
    if m24_mobile_money_available and mobile_money_yes is None:
        return None
    if m24_mobile_money_available and mobile_money_yes is True:
        if _get(responses, "fin17b") != Response(ResponseState.ANSWERED, 2):
            return None
    elif _get(responses, "fin17b").state not in {
        ResponseState.NOT_ASKED,
        ResponseState.NOT_APPLICABLE,
    }:
        return None
    if _get(responses, "fin17a").source_code == 1 or _get(responses, "fin17b").source_code == 1:
        return 1.0
    if _get(responses, "fin17f").state not in {
        ResponseState.NOT_ASKED,
        ResponseState.NOT_APPLICABLE,
    }:
        return None
    if _get(responses, "fin18").source_code != 2:
        return None
    return 0.0


def _mapped(variable: str, response: Response) -> float | None:
    if response.state is not ResponseState.ANSWERED:
        return None
    value = RESPONSE_MAPPINGS[variable].get(response.source_code)
    if value is None or not isfinite(value):
        return None
    return value


def compute_dimension_scores(
    responses: Mapping[str, Response],
    m24_mobile_money_available: bool | None = None,
) -> tuple[dict[str, float | None], dict[str, int]]:
    invalid_items = {
        issue.variable
        for issue in validate_routing(responses, m24_mobile_money_available)
    }
    values: dict[str, float | None] = {
        variable: (
            None
            if variable in invalid_items
            else _mapped(variable, _get(responses, variable))
        )
        for variables in DIMENSIONS.values()
        for variable in variables
        if variable not in {"internet_use", "saved"}
    }
    values["internet_use"] = (
        None
        if {"con24", "con25"}.intersection(invalid_items)
        else derive_internet_use(responses)
    )
    values["saved"] = derive_saved(responses, m24_mobile_money_available)
    scores: dict[str, float | None] = {}
    counts: dict[str, int] = {}
    for dimension, features in DIMENSIONS.items():
        valid = [values.get(feature) for feature in features]
        valid = [value for value in valid if value is not None]
        counts[dimension] = len(valid)
        scores[dimension] = (
            sum(valid) / len(valid)
            if len(valid) >= MINIMUM_VALID_INDICATORS
            else None
        )
    return scores, counts


def _valid_artifact(artifact: object, expected: type) -> bool:
    return (
        isinstance(artifact, expected)
        and artifact.validation_status == "VALIDATED"
        and artifact.version == PIPELINE_NAME
        and artifact.score_contract_version == SCORE_CONTRACT_VERSION
    )


def build_assessment_response(
    responses: Mapping[str, Response],
    case_context: Mapping[str, str],
    model: ModelArtifact | None = None,
    surrogate: SurrogateArtifact | None = None,
    recommendation_reference: RecommendationArtifact | None = None,
    m24_mobile_money_available: bool | None = None,
) -> dict[str, object]:
    scores, valid_counts = compute_dimension_scores(
        responses, m24_mobile_money_available
    )
    route_issues = validate_routing(responses, m24_mobile_money_available)
    complete = all(value is not None for value in scores.values())
    result: dict[str, object] = {
        "assessment_version": PIPELINE_NAME,
        "score_contract_version": SCORE_CONTRACT_VERSION,
        "case_context": dict(case_context),
        "response_states": {
            variable: {
                "state": _get(responses, variable).state.value,
                "source_code": _get(responses, variable).source_code,
            }
            for variable in QUESTION_CODE_DOMAINS
        },
        "dimension_scores": scores,
        "dimension_status": {
            dimension: (
                "AVAILABLE"
                if score is not None
                else "INSUFFICIENT_VALID_INDICATORS"
            )
            for dimension, score in scores.items()
        },
        "valid_indicator_counts": valid_counts,
        "routing_issues": [
            {"code": issue.code, "variable": issue.variable} for issue in route_issues
        ],
        "profile": None,
        "profile_unavailable_reason": "ALL_FIVE_DIMENSIONS_REQUIRED",
        "shap": None,
        "shap_unavailable_reason": "NEW_VALIDATED_SURROGATE_REQUIRED",
        "gaps": None,
        "recommendations": None,
        "recommendations_unavailable_reason": "VALIDATED_RECOMMENDATION_REFERENCE_REQUIRED",
    }
    if not complete:
        return result
    if route_issues:
        result["profile_unavailable_reason"] = "SOURCE_ROUTE_VALIDATION_FAILED"
        result["shap_unavailable_reason"] = "SOURCE_ROUTE_VALIDATION_FAILED"
        result["recommendations_unavailable_reason"] = "SOURCE_ROUTE_VALIDATION_FAILED"
        return result
    valid_scores = {key: float(value) for key, value in scores.items() if value is not None}
    if not _valid_artifact(model, ModelArtifact) or model.predict_profile is None:
        result["profile_unavailable_reason"] = "NEW_VALIDATED_KMEANS_ARTIFACT_REQUIRED"
        return result
    profile = model.predict_profile(valid_scores)
    result["profile"] = profile
    result["profile_unavailable_reason"] = None
    if (
        _valid_artifact(surrogate, SurrogateArtifact)
        and surrogate.source_model_version == model.version
        and surrogate.explain is not None
    ):
        result["shap"] = list(surrogate.explain(valid_scores))
        result["shap_unavailable_reason"] = None
    if (
        _valid_artifact(recommendation_reference, RecommendationArtifact)
        and recommendation_reference.recommend is not None
    ):
        result["gaps"] = [
            {"dimension": dimension, "gap": 1.0 - score}
            for dimension, score in valid_scores.items()
        ]
        result["recommendations"] = list(
            recommendation_reference.recommend(valid_scores)
        )
        result["recommendations_unavailable_reason"] = None
    return result
