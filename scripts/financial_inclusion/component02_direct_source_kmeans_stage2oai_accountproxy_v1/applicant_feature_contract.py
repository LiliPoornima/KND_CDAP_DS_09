"""Stage 20 research-only applicant questionnaire transformation contract.

This module does not load or modify model artifacts. It transforms supported
questionnaire responses into the frozen 16 indicator names and fails closed
for unresolved constructed indicators and source-universe/localization gates.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Mapping

from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.pipeline_common import (
    DIMENSIONS,
    RESPONSE_MAPPINGS,
)


QUESTIONNAIRE_VERSION = "component02_applicant_questionnaire_v1"
ASSESSMENT_CONTRACT_VERSION = "component02_applicant_feature_contract_v1"
MINIMUM_VALID_INDICATORS = 1


class ResponseState(StrEnum):
    ANSWERED = "ANSWERED"
    MISSING = "MISSING"
    NOT_ASKED = "NOT_ASKED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    DONT_KNOW = "DONT_KNOW"
    REFUSED = "REFUSED"


@dataclass(frozen=True)
class ApplicantResponse:
    state: ResponseState
    source_code: int | None
    provenance: Mapping[str, Any] | None = None


# Published response codes in the Global Findex 2025 source codebook.
RESPONSE_CODES: dict[str, dict[int, str]] = {
    "con1": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "con24": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "con25": {1: "Yes", 2: "No", 8: "Don't know", 9: "Refused"},
    "con9": {1: "Smartphone", 2: "Basic text phone", 8: "Don't know", 9: "Refused"},
    "con12": {
        1: "Daily", 2: "Weekly", 3: "Monthly", 4: "Less than once a month",
        7: "Never", 8: "Don't know", 9: "Refused",
    },
    "con18": {1: "Yes", 2: "No", 8: "Don't know", 9: "Refused"},
    "con19": {1: "Yes", 2: "No", 8: "Don't know", 9: "Refused"},
    "con21": {1: "Yes", 2: "No", 8: "Don't know", 9: "Refused"},
    "con23": {1: "Yes", 2: "No", 8: "Don't know", 9: "Refused"},
    "fin1": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "fin2": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp19480_r": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp21386": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp19515": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp19507": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp19522": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp21388_r": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp21384_r": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp21392_r": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp14940": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "fin25e2": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "fin26a": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "fin26b": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp19548_r": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp19516_r": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp19508_r": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp19523_r": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp21389_r": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp21385_r": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp19504_r": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "wp21393_r": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "fin17a": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "fin17b": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "fin17c": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "fin17f": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "fin18": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "fin24": {
        1: "Savings", 2: "Family, relatives or friends", 3: "Money from working",
        4: "Loan", 5: "Selling something owned", 6: "Another source",
        7: "Could not come up with the money", 8: "Don't know", 9: "Refused",
    },
    "fin24a": {1: "Very difficult", 2: "Somewhat difficult", 3: "Not difficult at all", 4: "Don't know", 5: "Refused"},
    "fin24b": {1: "Less than two weeks", 2: "About one month", 3: "About two months", 4: "More than two months", 5: "Don't know", 6: "Refused"},
}

INDICATOR_STATUS = {
    "con1": ("VERIFIED", "Direct source question and training mapping are documented."),
    "internet_use": ("VERIFIED", "Conservative CON24/CON25 construction is specified."),
    "con9": ("VERIFIED", "Direct source question, phone-owner route and mapping are documented."),
    "con12": ("VERIFIED", "Direct ordered response mapping and phone-owner route are documented."),
    "account_fin": ("IMPLEMENTED_CONSTRUCTION_PARITY_UNVERIFIED", "Official acc24fin can be constructed from nine source answers plus I24 availability; those component answers are absent from the labeled training cohort, so empirical parity remains unverified."),
    "fin2": ("VERIFIED", "Direct debit/ATM card ownership item."),
    "fin25e2": ("VERIFIED_PROSPECTIVE_ROUTE_ONLY", "Question and binary mapping are direct; the historical FIN1/WP19480_R route cannot be reconstructed from training data."),
    "fin26a": ("VERIFIED_PROSPECTIVE_ROUTE_ONLY", "Question and binary mapping are direct; the historical FIN1/WP19480_R route cannot be reconstructed from training data."),
    "fin26b": ("VERIFIED_PROSPECTIVE_ROUTE_ONLY", "Question and binary mapping are direct; the historical FIN1/WP19480_R route cannot be reconstructed from training data."),
    "con18": ("VERIFIED", "Direct phone-lock item; ask only for a phone owner."),
    "con19": ("VERIFIED", "Direct phone PIN/password control item; ask only when CON18 is Yes."),
    "con21": ("VERIFIED", "Direct adverse-event item with the frozen reverse mapping."),
    "con23": ("PARTIAL_GATED", "Binary reverse mapping is known, but questionnaire total-sample universe conflicts with observed phone-owner-only coverage."),
    "saved": ("IMPLEMENTED_CONSTRUCTION_PARITY_UNVERIFIED", "The existing route-aware FIN17/FIN18 construction can be used with WP19480_R and official M24 availability; historical parity remains incomplete because training route inputs are absent."),
    "fin24a": ("PARTIAL_GATED", "Response mapping and 30-day reference period are known; the exact Sri Lanka local-GNI threshold is not specified in the evidence available for this contract."),
    "fin24b": ("VERIFIED", "Direct total-sample item with the frozen increasing resilience mapping."),
}


def _response(responses: Mapping[str, ApplicantResponse], variable: str) -> ApplicantResponse:
    return responses.get(variable, ApplicantResponse(ResponseState.MISSING, None))


def _answered_code(responses: Mapping[str, ApplicantResponse], variable: str) -> int | None:
    item = _response(responses, variable)
    return item.source_code if item.state is ResponseState.ANSWERED else None


def _mapped(responses: Mapping[str, ApplicantResponse], variable: str) -> float | None:
    code = _answered_code(responses, variable)
    return RESPONSE_MAPPINGS.get(variable, {}).get(code) if code is not None else None


def _yes_no_route(responses: Mapping[str, ApplicantResponse], variable: str) -> bool | None:
    code = _answered_code(responses, variable)
    if code == 1:
        return True
    if code == 2:
        return False
    return None


def _validate_items(responses: Mapping[str, ApplicantResponse]) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for variable, response in responses.items():
        if variable not in RESPONSE_CODES:
            errors.append({"code": "UNKNOWN_QUESTION_ID", "question_id": variable})
            continue
        if not isinstance(response, ApplicantResponse):
            errors.append({"code": "INVALID_RESPONSE_SHAPE", "question_id": variable})
            continue
        if response.state is ResponseState.ANSWERED:
            if response.source_code not in RESPONSE_CODES[variable]:
                errors.append({"code": "INVALID_RESPONSE_CODE", "question_id": variable})
            elif RESPONSE_CODES[variable][response.source_code] in {"Don't know", "Refused"}:
                errors.append({"code": "STATE_CODE_MISMATCH", "question_id": variable})
            if not response.provenance:
                errors.append({"code": "PROVENANCE_REQUIRED", "question_id": variable})
        elif response.state in {ResponseState.DONT_KNOW, ResponseState.REFUSED}:
            if response.source_code not in RESPONSE_CODES[variable]:
                errors.append({"code": "INVALID_NON_SUBSTANTIVE_CODE", "question_id": variable})
            elif RESPONSE_CODES[variable][response.source_code] != (
                "Don't know" if response.state is ResponseState.DONT_KNOW else "Refused"
            ):
                errors.append({"code": "STATE_CODE_MISMATCH", "question_id": variable})
            if not response.provenance:
                errors.append({"code": "PROVENANCE_REQUIRED", "question_id": variable})
        elif response.source_code is not None:
            errors.append({"code": "NONANSWER_STATE_MUST_NOT_HAVE_CODE", "question_id": variable})
        elif response.state is not ResponseState.MISSING and not response.provenance:
            errors.append({"code": "PROVENANCE_REQUIRED", "question_id": variable})
    return errors


def _route_check(
    responses: Mapping[str, ApplicantResponse],
    child: str,
    eligible: bool | None,
    errors: list[dict[str, str]],
) -> None:
    state = _response(responses, child).state
    skipped = {ResponseState.NOT_ASKED, ResponseState.NOT_APPLICABLE}
    if eligible is True and state in skipped:
        errors.append({"code": "REQUIRED_CONDITIONAL_RESPONSE_SKIPPED", "question_id": child})
    elif eligible is True and state is ResponseState.MISSING:
        errors.append({"code": "REQUIRED_CONDITIONAL_RESPONSE_MISSING", "question_id": child})
    elif eligible is False and state not in skipped:
        errors.append({"code": "CONTRADICTORY_OUT_OF_ROUTE_RESPONSE", "question_id": child})
    elif eligible is None and state not in skipped | {ResponseState.MISSING}:
        errors.append({"code": "CONDITIONAL_PARENT_UNRESOLVED", "question_id": child})


def validate_prospective_routes(
    responses: Mapping[str, ApplicantResponse],
    module_availability: Mapping[str, bool] | None = None,
) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    phone_owner = _yes_no_route(responses, "con1")
    for child in ("con9", "con12", "con18", "con21"):
        _route_check(responses, child, phone_owner, errors)
    _route_check(responses, "con19", _yes_no_route(responses, "con18"), errors)

    con24 = _answered_code(responses, "con24")
    _route_check(responses, "con25", con24 in {2, 3, 4} if con24 is not None else None, errors)

    fin1_yes = _yes_no_route(responses, "fin1")
    fin2_yes = _yes_no_route(responses, "fin2")
    mobile_yes = _yes_no_route(responses, "wp19480_r")
    usage_route = True if True in (fin1_yes, fin2_yes, mobile_yes) else (
        False if fin1_yes is False and fin2_yes is False and mobile_yes is False else None
    )
    for child in ("fin25e2", "fin26a", "fin26b"):
        _route_check(responses, child, usage_route, errors)

    government_parent = True if True in (_yes_no_route(responses, "wp21386"), _yes_no_route(responses, "wp19515")) else (
        False if _yes_no_route(responses, "wp21386") is False and _yes_no_route(responses, "wp19515") is False else None
    )
    _route_check(responses, "wp19516_r", government_parent, errors)
    _route_check(responses, "wp21388_r", government_parent, errors)
    gov_cash_code = _response(responses, "wp21388_r").source_code
    _route_check(responses, "wp21389_r", True if government_parent is True and gov_cash_code in {2, 3, 4} else False if government_parent is False or gov_cash_code == 1 else None, errors)

    wage_parent = _yes_no_route(responses, "wp19507")
    _route_check(responses, "wp19508_r", wage_parent, errors)
    _route_check(responses, "wp21384_r", wage_parent, errors)
    wage_cash_code = _response(responses, "wp21384_r").source_code
    _route_check(responses, "wp21385_r", True if wage_parent is True and wage_cash_code in {2, 3, 4} else False if wage_parent is False or wage_cash_code == 1 else None, errors)

    agriculture_parent = _yes_no_route(responses, "wp19522")
    _route_check(responses, "wp19523_r", agriculture_parent, errors)
    _route_check(responses, "wp21392_r", agriculture_parent, errors)
    agriculture_cash_code = _response(responses, "wp21392_r").source_code
    _route_check(responses, "wp21393_r", True if agriculture_parent is True and agriculture_cash_code in {2, 3, 4} else False if agriculture_parent is False or agriculture_cash_code == 1 else None, errors)
    _route_check(responses, "wp19504_r", _yes_no_route(responses, "wp14940"), errors)

    availability = (module_availability or {}).get("M24")
    mobile_route = mobile_yes
    fin17b_route = (
        False if availability is False or mobile_route is False
        else True if availability is True and mobile_route is True
        else None
    )
    _route_check(responses, "fin17b", fin17b_route, errors)
    fin17a_yes = _yes_no_route(responses, "fin17a")
    fin17b_yes = _yes_no_route(responses, "fin17b")
    fin17f_route = True if True in (fin17a_yes, fin17b_yes) else (
        False if fin17a_yes is False and fin17b_yes is False else None
    )
    _route_check(responses, "fin17f", fin17f_route, errors)
    if True in (fin17a_yes, fin17b_yes, _yes_no_route(responses, "fin17c"), _yes_no_route(responses, "fin17f")):
        fin18_route: bool | None = False
    elif any(_response(responses, name).state in {ResponseState.DONT_KNOW, ResponseState.REFUSED, ResponseState.MISSING} for name in ("fin17a", "fin17b", "fin17c", "fin17f")):
        fin18_route = None
    else:
        fin18_route = True
    _route_check(responses, "fin18", fin18_route, errors)

    fin24 = _answered_code(responses, "fin24")
    _route_check(responses, "fin24a", fin24 in {1, 2, 3, 4, 5, 6} if fin24 is not None else None, errors)
    return errors


def derive_internet_use(responses: Mapping[str, ApplicantResponse]) -> float | None:
    con24 = _response(responses, "con24")
    con25 = _response(responses, "con25")
    if con24.state is not ResponseState.ANSWERED:
        return None
    if con24.source_code == 1:
        return 1.0 if con25.state in {ResponseState.NOT_ASKED, ResponseState.NOT_APPLICABLE} else None
    if con24.source_code != 2 or con25.state is not ResponseState.ANSWERED:
        return None
    return {1: 1.0, 2: 0.0}.get(con25.source_code)


def _response_map(responses: Mapping[str, ApplicantResponse]) -> dict[str, float | None]:
    result: dict[str, float | None] = {name: _mapped(responses, name) for name in RESPONSE_MAPPINGS}
    result["internet_use"] = derive_internet_use(responses)
    availability = _response(responses, "_module_I24").source_code
    components = (
        "fin1", "fin2", "wp19516_r", "wp19508_r", "wp19523_r",
        "wp21389_r", "wp21385_r", "wp19504_r", "wp21393_r",
    )
    component_codes = [_answered_code(responses, name) for name in components]
    if availability == 1 and any(code == 1 for code in component_codes):
        result["account_fin"] = 1.0
    elif availability == 1 and all(code == 2 for code in component_codes):
        result["account_fin"] = 0.0
    else:
        result["account_fin"] = None

    from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1 import assessment

    state_names = {ResponseState.DONT_KNOW: assessment.ResponseState.DONT_KNOW}
    assessment_responses = {
        name: assessment.Response(
            state_names[item.state] if item.state in state_names else assessment.ResponseState(item.state.value),
            item.source_code,
        )
        for name, item in responses.items()
        if name in assessment.QUESTION_CODE_DOMAINS
    }
    m24 = _response(responses, "_module_M24").source_code
    result["saved"] = assessment.derive_saved(
        assessment_responses,
        m24_mobile_money_available=(m24 == 1) if m24 in {0, 1} else None,
    )
    return result


def transform_applicant(
    responses: Mapping[str, ApplicantResponse],
    *,
    country_code: str,
    module_availability: Mapping[str, bool] | None = None,
    fin24a_localization: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Transform inputs and return mathematical scores plus fail-closed status."""
    errors = _validate_items(responses)
    errors.extend(validate_prospective_routes(responses, module_availability))
    responses_with_metadata = dict(responses)
    i24 = (module_availability or {}).get("I24")
    m24 = (module_availability or {}).get("M24")
    if i24 is not None:
        responses_with_metadata["_module_I24"] = ApplicantResponse(
            ResponseState.ANSWERED, int(i24),
            {"capture_method": "IMPORT", "source_reference": "official economy/wave module map"},
        )
    if m24 is not None:
        responses_with_metadata["_module_M24"] = ApplicantResponse(
            ResponseState.ANSWERED, int(m24),
            {"capture_method": "IMPORT", "source_reference": "official economy/wave module map"},
        )
    values = _response_map(responses_with_metadata)
    gated = {
        "account_fin": "EMPIRICAL_TRAINING_FORM_PARITY_UNVERIFIED",
        "saved": "EMPIRICAL_TRAINING_FORM_PARITY_UNVERIFIED",
        "con23": "UNRESOLVED_SOURCE_QUESTION_UNIVERSE",
    }
    if values.get("account_fin") is None:
        gated["account_fin"] = "ACCOUNT_FIN_COMPONENTS_OR_I24_METADATA_UNRESOLVED"
    if values.get("saved") is None:
        gated["saved"] = "SAVED_ROUTE_OR_M24_METADATA_UNRESOLVED"
    localization_ok = bool(
        fin24a_localization
        and fin24a_localization.get("country_code") == country_code
        and fin24a_localization.get("benchmark_id")
        and fin24a_localization.get("currency")
        and fin24a_localization.get("amount")
        and fin24a_localization.get("evidence_source")
        and fin24a_localization.get("verification_status") == "OFFICIALLY_VERIFIED"
    )
    if not localization_ok:
        gated["fin24a"] = "UNRESOLVED_COUNTRY_LOCALIZATION"

    scores: dict[str, float | None] = {}
    dimension_details: dict[str, dict[str, Any]] = {}
    all_feature_count = 0
    for dimension, indicators in DIMENSIONS.items():
        included = [name for name in indicators if values.get(name) is not None]
        excluded = [name for name in indicators if values.get(name) is None]
        score = sum(float(values[name]) for name in included) / len(included) if included else None
        authorized_excluded = [name for name in indicators if name in gated]
        scores[dimension] = score
        all_feature_count += len(included)
        dimension_details[dimension] = {
            "score": score,
            "valid_indicator_count": len(included),
            "maximum_indicator_count": len(indicators),
            "coverage_pct": len(included) / len(indicators) * 100.0,
            "included_indicators": included,
            "excluded_indicators": excluded,
            "missing_or_unresolved_reasons": {
                name: gated.get(name, "NO_SUBSTANTIVE_ANSWER") for name in excluded
            },
            "coverage_warnings": (["LOW_DIMENSION_COVERAGE_SINGLE_INDICATOR"] if len(included) == 1 else []),
            "mathematically_calculable": score is not None,
            "authorized_for_live_assessment": False,
        }

    blockers = sorted(set(gated.values()))
    blockers.append("TRAINING_FORM_PARITY_NOT_ESTABLISHED_FOR_PROFILE_ASSIGNMENT")
    blockers.extend(error["code"] for error in errors)
    indicators_complete = all(values.get(name) is not None for names in DIMENSIONS.values() for name in names)
    return {
        "assessment_contract_version": ASSESSMENT_CONTRACT_VERSION,
        "questionnaire_version": QUESTIONNAIRE_VERSION,
        "country_code": country_code,
        "indicators": values,
        "indicator_status": {name: INDICATOR_STATUS[name][0] for names in DIMENSIONS.values() for name in names},
        "dimensions": dimension_details,
        "validation_errors": errors,
        "unresolved_indicators": gated,
        "assessment_readiness": "BLOCKED",
        "profile_assignment_permitted": False,
        "assessment_block_reasons": sorted(set(blockers + (["REQUIRED_INDICATOR_INPUTS_INCOMPLETE"] if not indicators_complete else []))),
        "substantive_indicator_count": all_feature_count,
        "response_provenance": {
            name: dict(response.provenance or {}) for name, response in responses.items()
        },
    }
