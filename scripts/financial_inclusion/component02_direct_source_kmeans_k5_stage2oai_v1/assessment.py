"""Fail-closed response, routing, scoring, and artifact gates for Stage 2O-AI v1."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Callable, Mapping, Sequence


VERSION = "component02_direct_source_kmeans_k5_stage2oai_v1"
SCORE_CONTRACT_VERSION = f"{VERSION}:equal-item-mean:min-2-v1"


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
        if self.state in (ResponseState.ANSWERED, ResponseState.DONT_KNOW, ResponseState.REFUSED):
            if self.source_code is None:
                raise ValueError(f"{self.state.value} requires its original source code")
        elif self.source_code is not None:
            raise ValueError(f"{self.state.value} must not carry a source code")


@dataclass(frozen=True)
class RouteIssue:
    code: str
    variable: str
    detail: str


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
    gap_thresholds: Mapping[str, float]
    recommend: Callable[[str], Sequence[Mapping[str, object]]] | None


DIMENSION_FEATURES: dict[str, tuple[str, ...]] = {
    "Digital Connectivity": ("con1", "internet_use", "con9", "con12"),
    "Financial Access": ("fin1", "fin2"),
    "Digital Financial Usage": ("fin25e2", "fin26a", "fin26b"),
    "Digital Safety": ("con18", "con19", "con21", "con23"),
    "Financial Resilience": ("saved", "fin24a", "fin24b"),
}

MINIMUM_VALID_INDICATORS = 2

RESPONSE_MAPPINGS: dict[str, dict[int, float]] = {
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
    "fin24b": {1: 0.0, 2: 1.0 / 3.0, 3: 2.0 / 3.0, 4: 1.0},
}

QUESTION_CODE_DOMAINS: dict[str, tuple[int, ...]] = {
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
}

DK_CODES = {
    variable: (3 if variable in ("con1", "con24", "fin24") else 8 if variable.startswith("con") else 3)
    for variable in QUESTION_CODE_DOMAINS
}
REFUSED_CODES = {
    variable: (4 if variable in ("con1", "con24", "fin24") else 9 if variable.startswith("con") else 4)
    for variable in QUESTION_CODE_DOMAINS
}
DK_CODES["con25"] = 8
REFUSED_CODES["con25"] = 9
DK_CODES["fin24a"] = 4
REFUSED_CODES["fin24a"] = 5
DK_CODES["fin24b"] = 5
REFUSED_CODES["fin24b"] = 6


def response_from_code(variable: str, code: int | None) -> Response:
    """Create a state envelope without collapsing DK/refusal into missing."""
    if variable not in QUESTION_CODE_DOMAINS:
        raise ValueError(f"Unknown source variable: {variable}")
    if code is None:
        return Response(ResponseState.MISSING)
    if code not in QUESTION_CODE_DOMAINS[variable]:
        raise ValueError(f"Invalid response code {code} for {variable}")
    if code == DK_CODES[variable]:
        return Response(ResponseState.DONT_KNOW, code)
    if code == REFUSED_CODES[variable]:
        return Response(ResponseState.REFUSED, code)
    return Response(ResponseState.ANSWERED, code)


def _response(responses: Mapping[str, Response], variable: str) -> Response:
    return responses.get(variable, Response(ResponseState.MISSING))


def _yes(response: Response) -> bool | None:
    if response.state is ResponseState.ANSWERED:
        return response.source_code == 1
    return None


def _eligible_item(
    responses: Mapping[str, Response],
    variable: str,
    eligible: bool | None,
    issues: list[RouteIssue],
) -> None:
    state = _response(responses, variable).state
    skip_states = (ResponseState.NOT_ASKED, ResponseState.NOT_APPLICABLE)
    if eligible is True and state in skip_states:
        issues.append(RouteIssue("ROUTE_REQUIRED_BUT_SKIPPED", variable, "Official filter is satisfied but the item is marked not asked/not applicable."))
    elif eligible is False and state not in skip_states:
        issues.append(RouteIssue("OUT_OF_ROUTE_RESPONSE", variable, "Official filter is not satisfied; preserve the source response but do not score it."))
    elif eligible is None:
        issues.append(RouteIssue("ROUTE_PARENT_UNRESOLVED", variable, "A parent response needed to determine eligibility is missing or unresolved."))


def validate_response_codes(responses: Mapping[str, Response]) -> list[RouteIssue]:
    issues: list[RouteIssue] = []
    for variable, domain in QUESTION_CODE_DOMAINS.items():
        response = _response(responses, variable)
        if response.state in (ResponseState.MISSING, ResponseState.NOT_ASKED, ResponseState.NOT_APPLICABLE):
            continue
        code = response.source_code
        if code not in domain:
            issues.append(RouteIssue("INVALID_RESPONSE_CODE", variable, f"Source code {code} is outside the official code domain."))
        elif response.state is ResponseState.DONT_KNOW and code != DK_CODES[variable]:
            issues.append(RouteIssue("STATE_CODE_MISMATCH", variable, "DON'T_KNOW state does not match the source DK code."))
        elif response.state is ResponseState.REFUSED and code != REFUSED_CODES[variable]:
            issues.append(RouteIssue("STATE_CODE_MISMATCH", variable, "REFUSED state does not match the source refusal code."))
        elif response.state is ResponseState.ANSWERED and code in (DK_CODES[variable], REFUSED_CODES[variable]):
            issues.append(RouteIssue("STATE_CODE_MISMATCH", variable, "Non-substantive source code cannot be marked ANSWERED."))
    return issues


def validate_routing(responses: Mapping[str, Response]) -> list[RouteIssue]:
    """Validate conditional items against the official questionnaire filters."""
    issues: list[RouteIssue] = validate_response_codes(responses)
    phone_owner = _yes(_response(responses, "con1"))
    for item in ("con9", "con12", "con18", "con21"):
        _eligible_item(responses, item, phone_owner, issues)

    phone_lock = _yes(_response(responses, "con18"))
    _eligible_item(responses, "con19", phone_lock, issues)
    _eligible_item(responses, "con23", True, issues)

    fin1 = _yes(_response(responses, "fin1"))
    fin2 = _yes(_response(responses, "fin2"))
    fin13 = _yes(_response(responses, "wp19480_r"))
    if True in (fin1, fin2, fin13):
        usage_eligible: bool | None = True
    else:
        usage_eligible = False if fin1 is False and fin2 is False and fin13 is False else None
    for item in ("fin25e2", "fin26a", "fin26b"):
        _eligible_item(responses, item, usage_eligible, issues)

    fin17b_eligible = fin13
    _eligible_item(responses, "fin17b", fin17b_eligible, issues)
    fin17a_yes = _yes(_response(responses, "fin17a"))
    fin17b_response = _response(responses, "fin17b")
    fin17b_yes = (
        False
        if fin13 is False
        and fin17b_response.state in (ResponseState.NOT_ASKED, ResponseState.NOT_APPLICABLE)
        else _yes(fin17b_response)
    )
    fin17f_eligible = True if True in (fin17a_yes, fin17b_yes) else (
        None if None in (fin17a_yes, fin17b_yes) else False
    )
    _eligible_item(responses, "fin17f", fin17f_eligible, issues)

    prior = ("fin17a", "fin17b", "fin17c", "fin17f")
    prior_states = [_response(responses, item) for item in prior]
    if any(item.state is ResponseState.ANSWERED and item.source_code == 1 for item in prior_states):
        fin18_eligible: bool | None = False
    elif (
        fin17a_yes is not False
        or fin17b_yes is not False
        or _yes(_response(responses, "fin17c")) is not False
    ):
        fin18_eligible = None
    else:
        fin18_eligible = True
    _eligible_item(responses, "fin18", fin18_eligible, issues)

    fin24 = _response(responses, "fin24")
    fin24a_eligible = (
        fin24.source_code in (1, 2, 3, 4, 5, 6)
        if fin24.state is ResponseState.ANSWERED
        else None if fin24.state is ResponseState.MISSING else False
    )
    _eligible_item(responses, "fin24a", fin24a_eligible, issues)
    return issues


def _mapped_value(variable: str, response: Response) -> float | None:
    if response.state is not ResponseState.ANSWERED:
        return None
    value = RESPONSE_MAPPINGS.get(variable, {}).get(response.source_code)
    if value is None or not isfinite(value):
        return None
    return value


def derive_internet_use(responses: Mapping[str, Response]) -> float | None:
    """Conservative source-response derivation; DK/refusal never becomes No."""
    con24 = _response(responses, "con24")
    con25 = _response(responses, "con25")
    if con24.state is ResponseState.ANSWERED and con24.source_code == 1:
        if con25.state not in (ResponseState.NOT_ASKED, ResponseState.NOT_APPLICABLE):
            return None
        return 1.0
    if con24.source_code not in (2, 3, 4):
        return None
    if con25.state is ResponseState.ANSWERED and con25.source_code in (1, 2):
        return 1.0 if con25.source_code == 1 else 0.0
    return None


def derive_saved(
    responses: Mapping[str, Response],
) -> float | None:
    """Derive the any-saving indicator only from a route-complete negative path."""
    issues = validate_routing(responses)
    invalid_source_items = {issue.variable for issue in issues}
    source_items = ("fin17a", "fin17b", "fin17c", "fin17f", "fin18")
    for variable in source_items:
        response = _response(responses, variable)
        if variable not in invalid_source_items and response.state is ResponseState.ANSWERED and response.source_code == 1:
            return 1.0

    if invalid_source_items.intersection(source_items):
        return None
    fin13 = _response(responses, "wp19480_r")
    if fin13.state is not ResponseState.ANSWERED:
        return None
    if fin13.source_code == 1:
        fin17b = _response(responses, "fin17b")
        if fin17b.state is not ResponseState.ANSWERED or fin17b.source_code != 2:
            return None
    elif fin13.source_code == 2:
        if _response(responses, "fin17b").state not in (ResponseState.NOT_ASKED, ResponseState.NOT_APPLICABLE):
            return None
    else:
        return None

    for variable in ("fin17a", "fin17c"):
        response = _response(responses, variable)
        if response.state is not ResponseState.ANSWERED or response.source_code != 2:
            return None
    fin17a_yes = _response(responses, "fin17a").source_code == 1
    fin17b_yes = _response(responses, "fin17b").source_code == 1
    if fin17a_yes or fin17b_yes:
        fin17f = _response(responses, "fin17f")
        if fin17f.state is not ResponseState.ANSWERED or fin17f.source_code != 2:
            return None
    elif _response(responses, "fin17f").state not in (ResponseState.NOT_ASKED, ResponseState.NOT_APPLICABLE):
        return None
    fin18 = _response(responses, "fin18")
    if fin18.state is ResponseState.ANSWERED and fin18.source_code == 2:
        return 0.0
    return None


def compute_dimension_scores(
    responses: Mapping[str, Response],
) -> tuple[dict[str, float | None], dict[str, str], dict[str, int]]:
    issues = validate_routing(responses)
    invalid_items = {issue.variable for issue in issues}
    values: dict[str, float | None] = {
        variable: _mapped_value(variable, _response(responses, variable))
        for variables in DIMENSION_FEATURES.values()
        for variable in variables
        if variable not in ("internet_use", "saved")
    }
    values["internet_use"] = derive_internet_use(responses)
    values["saved"] = derive_saved(responses)
    for variable in invalid_items:
        if variable in values:
            values[variable] = None

    scores: dict[str, float | None] = {}
    statuses: dict[str, str] = {}
    counts: dict[str, int] = {}
    for dimension, features in DIMENSION_FEATURES.items():
        valid_values = [values.get(feature) for feature in features]
        valid_values = [value for value in valid_values if value is not None]
        counts[dimension] = len(valid_values)
        if len(valid_values) >= MINIMUM_VALID_INDICATORS:
            scores[dimension] = sum(valid_values) / len(valid_values)
            statuses[dimension] = "AVAILABLE"
        else:
            scores[dimension] = None
            statuses[dimension] = "INSUFFICIENT_VALID_INDICATORS"
    return scores, statuses, counts


def _valid_asset(asset: object, expected_type: type) -> bool:
    return isinstance(asset, expected_type) and (
        asset.validation_status == "VALIDATED"
        and asset.version == VERSION
        and asset.score_contract_version == SCORE_CONTRACT_VERSION
    )


def build_assessment_response(
    responses: Mapping[str, Response],
    case_context: Mapping[str, str],
    model: ModelArtifact | None = None,
    surrogate: SurrogateArtifact | None = None,
    recommendation_reference: RecommendationArtifact | None = None,
) -> dict[str, object]:
    scores, dimension_status, valid_counts = compute_dimension_scores(responses)
    route_issues = validate_routing(responses)
    complete = all(value is not None for value in scores.values())
    result: dict[str, object] = {
        "assessment_version": VERSION,
        "score_contract_version": SCORE_CONTRACT_VERSION,
        "case_context": dict(case_context),
        "response_states": {
            variable: {
                "state": _response(responses, variable).state.value,
                "source_code": _response(responses, variable).source_code,
            }
            for variable in QUESTION_CODE_DOMAINS
        },
        "dimension_scores": scores,
        "dimension_status": dimension_status,
        "valid_indicator_counts": valid_counts,
        "routing_issues": [
            {"code": issue.code, "variable": issue.variable, "detail": issue.detail}
            for issue in route_issues
        ],
        "profile": None,
        "profile_unavailable_reason": "ALL_FIVE_DIMENSIONS_REQUIRED",
        "shap": None,
        "shap_unavailable_reason": "NEW_VALIDATED_SURROGATE_REQUIRED",
        "gaps": None,
        "recommendations": None,
        "recommendations_unavailable_reason": "VALIDATED_SCORING_AND_RECOMMENDATION_REFERENCE_REQUIRED",
    }
    if not complete:
        return result
    if route_issues:
        result["profile_unavailable_reason"] = "SOURCE_ROUTE_VALIDATION_FAILED"
        result["shap_unavailable_reason"] = "SOURCE_ROUTE_VALIDATION_FAILED"
        result["recommendations_unavailable_reason"] = "SOURCE_ROUTE_VALIDATION_FAILED"
        return result
    valid_scores = {name: float(value) for name, value in scores.items() if value is not None}
    if not _valid_asset(model, ModelArtifact) or model.predict_profile is None:
        result["profile_unavailable_reason"] = "NEW_VALIDATED_KMEANS_ARTIFACT_REQUIRED"
        return result
    profile = model.predict_profile(valid_scores)
    result["profile"] = profile
    result["profile_unavailable_reason"] = None
    if (
        _valid_asset(surrogate, SurrogateArtifact)
        and surrogate.source_model_version == model.version
        and surrogate.explain is not None
    ):
        result["shap"] = list(surrogate.explain(valid_scores))
        result["shap_unavailable_reason"] = None
    else:
        result["shap_unavailable_reason"] = "NEW_VALIDATED_SURROGATE_REQUIRED"
    if (
        _valid_asset(recommendation_reference, RecommendationArtifact)
        and recommendation_reference.recommend is not None
        and set(recommendation_reference.gap_thresholds) == set(valid_scores)
    ):
        gaps = [
            dimension
            for dimension, threshold in recommendation_reference.gap_thresholds.items()
            if valid_scores[dimension] < threshold
        ]
        result["gaps"] = gaps
        result["recommendations"] = {
            dimension: list(recommendation_reference.recommend(dimension))
            for dimension in gaps
        }
        result["recommendations_unavailable_reason"] = None
    return result
