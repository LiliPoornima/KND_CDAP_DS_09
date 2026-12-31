"""Pydantic contracts for draft-only Component 02 assessment operations."""
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator


FORM_SCHEMA_VERSION = "2O-Y-v2.0"
ASSESSMENT_CONTRACT_VERSION = "2O-AD-v1.0"


class ResponseState(str, Enum):
    ANSWERED = "ANSWERED"
    DONT_KNOW = "DONT_KNOW"
    REFUSED = "REFUSED"
    NOT_ASKED = "NOT_ASKED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    MISSING = "MISSING"


class AssessmentStatus(str, Enum):
    DRAFT = "DRAFT"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    VALIDATED_DRAFT = "VALIDATED_DRAFT"
    BLOCKED_BY_SOURCE_DEFINITION = "BLOCKED_BY_SOURCE_DEFINITION"


class ResponseValue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: ResponseState
    code: StrictInt | None = None
    source_variable: str | None = Field(default=None, min_length=1, max_length=80)

    @model_validator(mode="after")
    def code_matches_state(self):
        if isinstance(self.code, bool):
            raise ValueError("Boolean values are not source response codes.")
        if self.state == ResponseState.ANSWERED and self.code is None:
            raise ValueError("ANSWERED response requires an original source code.")
        if self.state != ResponseState.ANSWERED and self.code is not None:
            raise ValueError("Only ANSWERED responses may carry a code; response state is preserved separately.")
        if isinstance(self.code, float) and not self.code.is_integer():
            raise ValueError("Response codes must be integers when numeric.")
        return self


class CreateDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: int = Field(gt=0)
    form_schema_version: str = Field(min_length=1, max_length=40)
    responses: dict[str, ResponseValue] = Field(default_factory=dict)
    client_request_id: str | None = Field(default=None, max_length=80)


class UpdateDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(ge=1)
    responses: dict[str, ResponseValue]


class ValidationIssue(BaseModel):
    field: str
    code: str
    message: str


class ReadinessResponse(BaseModel):
    assessment_id: str
    status: AssessmentStatus
    revision: int
    valid: bool
    structurally_valid: bool = False
    can_analyze: bool = False
    can_submit: bool = False
    missing_required_fields: list[str] = Field(default_factory=list)
    invalid_question_ids: list[str] = Field(default_factory=list)
    conditional_routing_errors: list[str] = Field(default_factory=list)
    unsupported_response_codes: list[str] = Field(default_factory=list)
    source_definition_blockers: list[str] = Field(default_factory=list)
    errors: list[ValidationIssue] = Field(default_factory=list)


class DraftResponse(BaseModel):
    assessment_id: str
    case_id: int
    status: AssessmentStatus
    form_schema_version: str
    assessment_contract_version: str
    revision: int
    created_at: str
    updated_at: str
    responses: dict[str, ResponseValue] = Field(default_factory=dict)
    readiness: ReadinessResponse | None = None


class HistoryResponse(BaseModel):
    case_id: int
    assessments: list[DraftResponse]
    next_cursor: str | None = None


class VerifiedOfficer(BaseModel):
    """Identity supplied only by a trusted server-side auth provider."""

    officer_id: str = Field(min_length=1, max_length=40)
    role: str = Field(min_length=1, max_length=80)
    branch_code: str | None = Field(default=None, max_length=40)


def response_json(values: dict[str, ResponseValue]) -> dict[str, dict[str, Any]]:
    return {key: value.model_dump(mode="json") for key, value in values.items()}

