"""Draft lifecycle and validation service. Deliberately contains no scoring call."""
from datetime import timezone
from typing import Any
from uuid import uuid4

from fastapi import HTTPException

from .schemas import (ASSESSMENT_CONTRACT_VERSION, FORM_SCHEMA_VERSION, AssessmentStatus,
                      CreateDraftRequest, DraftResponse, ReadinessResponse,
                      ResponseValue, UpdateDraftRequest, ValidationIssue, VerifiedOfficer)
from .validation import BLOCKED_SOURCE_FIELDS, normalize_response_keys, validate_responses

EDITABLE_STATUSES = {AssessmentStatus.DRAFT, AssessmentStatus.VALIDATION_FAILED,
                     AssessmentStatus.VALIDATED_DRAFT, AssessmentStatus.BLOCKED_BY_SOURCE_DEFINITION}


def authorize_case(case: Any | None, actor: VerifiedOfficer) -> None:
    if case is None:
        raise HTTPException(status_code=404, detail={"code": "case_not_found", "message": "Case was not found."})
    if actor.role.casefold() == "admin":
        return
    if case.assigned_officer_id != actor.officer_id:
        raise HTTPException(status_code=403, detail={"code": "case_access_denied", "message": "Officer is not authorized for this case."})


def _timestamp(value: Any) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def _stored_readiness(row: Any) -> ReadinessResponse | None:
    data = getattr(row, "validation_json", None) or None
    if not data:
        return None
    return ReadinessResponse.model_validate({"assessment_id": row.assessment_id, "status": row.status,
        "revision": row.revision, **data})


def serialize_draft(row: Any) -> DraftResponse:
    responses = {key: ResponseValue.model_validate(value) for key, value in (row.responses_json or {}).items()}
    return DraftResponse(assessment_id=row.assessment_id, case_id=row.case_id, status=row.status,
        form_schema_version=row.form_schema_version, assessment_contract_version=row.assessment_contract_version,
        revision=row.revision, created_at=_timestamp(row.created_at), updated_at=_timestamp(row.updated_at),
        responses=responses, readiness=_stored_readiness(row))


def _validate_contract_versions(form_version: str) -> None:
    if form_version != FORM_SCHEMA_VERSION:
        raise HTTPException(status_code=409, detail={"code": "schema_version_mismatch",
            "message": "The requested form or assessment contract version is not supported.",
            "supported_form_schema_version": FORM_SCHEMA_VERSION,
            "supported_assessment_contract_version": ASSESSMENT_CONTRACT_VERSION})


class Component02AssessmentService:
    def __init__(self, repository: Any):
        self.repository = repository

    def create_draft(self, payload: CreateDraftRequest, actor: VerifiedOfficer) -> DraftResponse:
        _validate_contract_versions(payload.form_schema_version)
        authorize_case(self.repository.get_case(payload.case_id), actor)
        if payload.client_request_id:
            existing = self.repository.get_by_client_request_id(actor.officer_id, payload.client_request_id)
            if existing is not None:
                if existing.case_id != payload.case_id:
                    raise HTTPException(status_code=409, detail={
                        "code": "idempotency_key_conflict",
                        "message": "Client request ID was already used for another case.",
                    })
                return serialize_draft(existing)
        normalized, issues = normalize_response_keys(payload.responses)
        if issues:
            raise HTTPException(status_code=422, detail={"code": "invalid_assessment_input",
                "errors": [issue.model_dump() for issue in issues]})
        row = self.repository.create({"assessment_id": str(uuid4()), "case_id": payload.case_id,
            "status": AssessmentStatus.DRAFT.value, "form_schema_version": payload.form_schema_version,
            "assessment_contract_version": ASSESSMENT_CONTRACT_VERSION,
            "responses_json": {k: v.model_dump(mode="json") for k, v in normalized.items()},
            "validation_json": {}, "branch_reference": actor.branch_code,
            "client_request_id": payload.client_request_id}, actor.officer_id)
        return serialize_draft(row)

    def get_draft(self, assessment_id: str, actor: VerifiedOfficer) -> DraftResponse:
        row = self.repository.get(assessment_id)
        if row is None:
            raise HTTPException(status_code=404, detail={"code": "assessment_not_found", "message": "Assessment was not found."})
        authorize_case(self.repository.get_case(row.case_id), actor)
        return serialize_draft(row)

    def update_draft(self, assessment_id: str, payload: UpdateDraftRequest,
                     actor: VerifiedOfficer) -> DraftResponse:
        row = self.repository.get(assessment_id)
        if row is None:
            raise HTTPException(status_code=404, detail={"code": "assessment_not_found", "message": "Assessment was not found."})
        authorize_case(self.repository.get_case(row.case_id), actor)
        if row.status not in {s.value for s in EDITABLE_STATUSES}:
            raise HTTPException(status_code=409, detail={"code": "invalid_status_transition", "message": "Only a draft can be updated."})
        if payload.expected_revision != row.revision:
            raise HTTPException(status_code=409, detail={"code": "revision_conflict", "message": "Draft revision changed; reload before editing."})
        normalized, issues = normalize_response_keys(payload.responses)
        if issues:
            raise HTTPException(status_code=422, detail={"code": "invalid_assessment_input",
                "errors": [issue.model_dump() for issue in issues]})
        merged = {k: ResponseValue.model_validate(v) for k, v in (row.responses_json or {}).items()}
        merged.update(normalized)
        saved = self.repository.update_draft(row, payload.expected_revision,
            {k: v.model_dump(mode="json") for k, v in merged.items()}, actor.officer_id)
        return serialize_draft(saved)

    def validate_draft(self, assessment_id: str, actor: VerifiedOfficer) -> ReadinessResponse:
        row = self.repository.get(assessment_id)
        if row is None:
            raise HTTPException(status_code=404, detail={"code": "assessment_not_found", "message": "Assessment was not found."})
        authorize_case(self.repository.get_case(row.case_id), actor)
        if row.status not in {s.value for s in EDITABLE_STATUSES}:
            raise HTTPException(status_code=409, detail={"code": "invalid_status_transition", "message": "Assessment cannot be validated from its current state."})
        result = validate_responses({k: ResponseValue.model_validate(v) for k, v in (row.responses_json or {}).items()})
        errors: list[ValidationIssue] = list(result["errors"])
        for key in result["missing_required_fields"]:
            errors.append(ValidationIssue(field=key, code="required_response_state_missing",
                                          message="Store an explicit response state, including MISSING or NOT_ASKED, for this contract field."))
        structural_complete = not errors
        if errors:
            status = AssessmentStatus.VALIDATION_FAILED
        elif result["source_definition_blockers"]:
            status = AssessmentStatus.BLOCKED_BY_SOURCE_DEFINITION
        else:
            status = AssessmentStatus.VALIDATED_DRAFT
        readiness = ReadinessResponse(assessment_id=row.assessment_id, status=status, revision=row.revision,
            valid=structural_complete and not result["source_definition_blockers"], structurally_valid=structural_complete,
            can_analyze=False, can_submit=False, missing_required_fields=result["missing_required_fields"],
            invalid_question_ids=result["invalid_question_ids"], conditional_routing_errors=result["conditional_routing_errors"],
            unsupported_response_codes=result["unsupported_response_codes"], source_definition_blockers=list(BLOCKED_SOURCE_FIELDS),
            errors=errors)
        validation = readiness.model_dump(mode="json", exclude={"assessment_id", "status", "revision"})
        self.repository.set_validation(row, row.revision, status.value, validation, actor.officer_id)
        return readiness

    def list_history(self, case_id: int, actor: VerifiedOfficer, limit: int = 50,
                     cursor: str | None = None, status: str | None = None) -> dict[str, Any]:
        authorize_case(self.repository.get_case(case_id), actor)
        rows, next_cursor = self.repository.history(case_id, min(max(limit, 1), 100), cursor, status)
        return {"case_id": case_id, "assessments": [serialize_draft(row) for row in rows], "next_cursor": next_cursor}

