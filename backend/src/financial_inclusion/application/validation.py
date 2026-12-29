"""Source-aware validation for the v2.0 draft form; never scores data."""
import json
from pathlib import Path
from typing import Any

from .schemas import ResponseState, ResponseValue, ValidationIssue

ROOT = Path(__file__).resolve().parents[4]
FORM_PATH = ROOT / "data/financial_inclusion/reference/component02_customer_assessment_form_schema_v2.0.json"
BLOCKED_SOURCE_FIELDS = ("receive_wages", "receive_transfers")
SCORING_INPUTS = (
    "con1", "internet_use", "con9", "con12", "account", "account_mob", "fin2",
    "anydigpayment", "pay_utilities", "receive_wages", "receive_transfers",
    "domestic_remittances", "con18", "con19", "con21", "con23", "saved", "fin24a", "fin24b",
)

DIRECT_SOURCE_DOMAINS = {
    "con1": {1, 2}, "con9": {1, 2}, "con12": {1, 2, 3, 4, 7},
    "con24": {1, 2}, "con25": {1, 2}, "fin2": {1, 2},
    "con18": {1, 2}, "con19": {1, 2}, "con21": {1, 2}, "con23": {1, 2},
    "fin24a": {1, 2, 3}, "fin24b": {1, 2, 3, 4},
    "account": {0, 1}, "account_mob": {0, 1}, "internet_use": {0, 1},
    "anydigpayment": {0, 1}, "saved": {0, 1}, "pay_utilities": {1, 2, 3, 4, 5},
    "domestic_remittances": {1, 2, 3, 4},
}


def _load_form() -> dict[str, Any]:
    return json.loads(FORM_PATH.read_text(encoding="utf-8"))


FORM = _load_form()
QUESTION_ID_TO_VARIABLE: dict[str, str] = {}
KNOWN_RESPONSE_FIELDS = set(SCORING_INPUTS)
for section in FORM.get("sections", []):
    for question in section.get("questions", []):
        variable = question.get("source_variable")
        question_id = question.get("question_id")
        if variable:
            KNOWN_RESPONSE_FIELDS.add(variable)
            if question_id:
                QUESTION_ID_TO_VARIABLE[question_id] = variable
    KNOWN_RESPONSE_FIELDS.update(section.get("metadata_fields", []))
# Identity/review metadata are stored in the assessment header, never responses.
KNOWN_RESPONSE_FIELDS.difference_update({
    "assessment_reference_id", "assessment_date", "institution_reference_optional",
    "branch_reference_optional", "officer_reference", "customer_consent_status", "assessment_status",
})

# Use the official schema's option codes for direct question fields where listed.
for section in FORM.get("sections", []):
    for question in section.get("questions", []):
        variable = question.get("source_variable")
        codes = set()
        for option in question.get("options", []):
            value = option.get("code", option.get("value"))
            label = str(option.get("label", "")).casefold()
            is_non_substantive = any(term in label for term in (
                "don't know", "dont know", "refus", "prefer not", "not applicable",
                "not asked", "not available", "missing",
            ))
            if isinstance(value, (int, float)) and not isinstance(value, bool) and not is_non_substantive:
                codes.add(int(value))
        if variable and codes:
            DIRECT_SOURCE_DOMAINS[variable] = codes


def normalize_response_keys(raw: dict[str, ResponseValue]) -> tuple[dict[str, ResponseValue], list[ValidationIssue]]:
    normalized: dict[str, ResponseValue] = {}
    issues: list[ValidationIssue] = []
    for incoming, value in raw.items():
        canonical = QUESTION_ID_TO_VARIABLE.get(incoming, incoming)
        if canonical not in KNOWN_RESPONSE_FIELDS:
            issues.append(ValidationIssue(field=incoming, code="unknown_question_id", message="Question or model input is not defined by form schema 2O-Y-v2.0."))
            continue
        if canonical in normalized:
            issues.append(ValidationIssue(field=canonical, code="duplicate_field", message="Provide a response once using either the source variable or question ID."))
            continue
        if value.source_variable and value.source_variable != canonical:
            issues.append(ValidationIssue(field=canonical, code="source_variable_mismatch", message="source_variable must match the canonical form field."))
            continue
        if canonical in BLOCKED_SOURCE_FIELDS and value.state == ResponseState.ANSWERED:
            issues.append(ValidationIssue(field=canonical, code="source_definition_blocked", message="This constructed input cannot accept an answered value until its authoritative formula is resolved."))
            continue
        if value.state == ResponseState.ANSWERED:
            domain = DIRECT_SOURCE_DOMAINS.get(canonical)
            if domain is None or int(value.code) not in domain:
                issues.append(ValidationIssue(field=canonical, code="unsupported_response_code", message="Response code is outside the documented substantive code domain."))
                continue
        normalized[canonical] = value.model_copy(update={"source_variable": canonical})
    return normalized, issues


def _answered(responses: dict[str, ResponseValue], key: str) -> int | None:
    value = responses.get(key)
    if value is None or value.state != ResponseState.ANSWERED:
        return None
    return int(value.code)


def _route_error(responses: dict[str, ResponseValue], parent: str, child: str, should_ask: bool | None) -> ValidationIssue | None:
    value = responses.get(child)
    if value is None or should_ask is None:
        return None
    if not should_ask and value.state != ResponseState.NOT_ASKED:
        return ValidationIssue(field=child, code="conditional_route_mismatch", message=f"{child} must be NOT_ASKED because documented parent route {parent} is false.")
    if should_ask and value.state == ResponseState.NOT_ASKED:
        return ValidationIssue(field=child, code="conditional_route_mismatch", message=f"{child} is in the documented asked universe because parent route {parent} is true.")
    return None


def validate_responses(responses: dict[str, ResponseValue]) -> dict[str, Any]:
    normalized, errors = normalize_response_keys(responses)
    invalid_ids = sorted({e.field for e in errors if e.code in {"unknown_question_id", "source_variable_mismatch", "duplicate_field"}})
    unsupported = sorted({e.field for e in errors if e.code in {"unsupported_response_code", "source_definition_blocked"}})
    routes: list[ValidationIssue] = []

    phone = _answered(normalized, "con1")
    if phone is not None:
        for child in ("con9", "con12", "con18", "con19", "con21", "con23"):
            issue = _route_error(normalized, "con1", child, phone == 1)
            if issue: routes.append(issue)
    elif normalized.get("con1") and normalized["con1"].state != ResponseState.ANSWERED:
        for child in ("con9", "con12", "con18", "con19", "con21", "con23"):
            child_value = normalized.get(child)
            if child_value and child_value.state == ResponseState.ANSWERED:
                routes.append(ValidationIssue(field=child, code="route_parent_unresolved", message=f"Cannot accept an answered {child} without a substantive con1 route response."))

    lock = _answered(normalized, "con18")
    if lock is not None:
        issue = _route_error(normalized, "con18", "con19", lock == 1)
        if issue: routes.append(issue)
    elif normalized.get("con18") and normalized["con18"].state != ResponseState.ANSWERED:
        child = normalized.get("con19")
        if child and child.state == ResponseState.ANSWERED:
            routes.append(ValidationIssue(field="con19", code="route_parent_unresolved", message="Cannot accept an answered con19 without a substantive con18 route response."))

    con24 = _answered(normalized, "con24")
    if con24 is not None:
        issue = _route_error(normalized, "con24", "con25", con24 == 2)
        if issue: routes.append(issue)
    elif normalized.get("con24") and normalized["con24"].state != ResponseState.ANSWERED:
        child = normalized.get("con25")
        if child and child.state == ResponseState.ANSWERED:
            routes.append(ValidationIssue(field="con25", code="route_parent_unresolved", message="Cannot accept an answered con25 without a substantive con24 route response."))

    fin24 = _answered(normalized, "fin24")
    if fin24 is not None and "fin24a" in normalized:
        issue = _route_error(normalized, "fin24", "fin24a", fin24 in {1, 2, 3, 4, 5, 6})
        if issue: routes.append(issue)
    elif normalized.get("fin24") and normalized["fin24"].state != ResponseState.ANSWERED:
        child = normalized.get("fin24a")
        if child and child.state == ResponseState.ANSWERED:
            routes.append(ValidationIssue(field="fin24a", code="route_parent_unresolved", message="Cannot accept fin24a without a substantive fin24 route response."))

    # The scoring contract requires all 19 keys, even when a response is
    # explicitly represented as MISSING/NOT_ASKED/DK/refusal.
    missing = sorted(set(SCORING_INPUTS) - set(normalized))
    errors.extend(routes)
    valid = not errors and not missing
    blocked = list(BLOCKED_SOURCE_FIELDS)
    return {
        "normalized_responses": normalized,
        "valid": valid,
        "missing_required_fields": missing,
        "invalid_question_ids": invalid_ids,
        "conditional_routing_errors": sorted({e.field for e in routes}),
        "unsupported_response_codes": unsupported,
        "source_definition_blockers": blocked,
        "errors": errors,
    }

