"""Draft-only Component 02 API. All routes fail closed without verified auth."""
from collections.abc import Generator

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.src.financial_inclusion.application.repository import Component02AssessmentRepository
from backend.src.financial_inclusion.application.schemas import (
    AssessmentStatus, CreateDraftRequest, DraftResponse, HistoryResponse,
    ReadinessResponse, UpdateDraftRequest, VerifiedOfficer,
)
from backend.src.financial_inclusion.application.service import Component02AssessmentService
from frontend.api.db import get_session

router = APIRouter(prefix="/api/financial-inclusion", tags=["component02-assessments"])


def get_verified_officer() -> VerifiedOfficer:
    """Auth-provider integration boundary; no verified provider exists yet.

    Do not read X-Officer-Id or browser/localStorage data here. Until the
    application installs a server-verified provider, customer draft operations
    return 503 and fail closed.
    """
    raise HTTPException(status_code=503, detail={
        "code": "verified_auth_provider_unavailable",
        "message": "Component 02 draft access requires a server-verified officer identity provider.",
    })


def get_assessment_repository() -> Generator[Component02AssessmentRepository, None, None]:
    session: Session | None = None
    try:
        session = get_session()
    except Exception as exc:
        # Avoid returning database URLs, exception text or internal paths.
        raise HTTPException(status_code=503, detail={
            "code": "assessment_persistence_unavailable",
            "message": "Component 02 draft persistence is unavailable.",
        }) from exc
    try:
        yield Component02AssessmentRepository(session)
    finally:
        session.close()


def _service(repository: Component02AssessmentRepository) -> Component02AssessmentService:
    return Component02AssessmentService(repository)


def _database_safe(call):
    try:
        return call()
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail={
            "code": "assessment_persistence_unavailable",
            "message": "Component 02 draft persistence is unavailable.",
        }) from exc


@router.post("/assessments", response_model=DraftResponse, status_code=201)
def create_component02_draft(
    payload: CreateDraftRequest,
    actor: VerifiedOfficer = Depends(get_verified_officer),
    repository: Component02AssessmentRepository = Depends(get_assessment_repository),
):
    return _database_safe(lambda: _service(repository).create_draft(payload, actor))


@router.get("/assessments/{assessment_id}", response_model=DraftResponse)
def get_component02_assessment(
    assessment_id: str,
    actor: VerifiedOfficer = Depends(get_verified_officer),
    repository: Component02AssessmentRepository = Depends(get_assessment_repository),
):
    return _database_safe(lambda: _service(repository).get_draft(assessment_id, actor))


@router.patch("/assessments/{assessment_id}", response_model=DraftResponse)
def patch_component02_draft(
    assessment_id: str,
    payload: UpdateDraftRequest,
    actor: VerifiedOfficer = Depends(get_verified_officer),
    repository: Component02AssessmentRepository = Depends(get_assessment_repository),
):
    return _database_safe(lambda: _service(repository).update_draft(assessment_id, payload, actor))


@router.post("/assessments/{assessment_id}/validate", response_model=ReadinessResponse)
def validate_component02_draft(
    assessment_id: str,
    actor: VerifiedOfficer = Depends(get_verified_officer),
    repository: Component02AssessmentRepository = Depends(get_assessment_repository),
):
    return _database_safe(lambda: _service(repository).validate_draft(assessment_id, actor))


@router.get("/cases/{case_id}/assessments", response_model=HistoryResponse)
def list_component02_assessment_history(
    case_id: int,
    status: AssessmentStatus | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=100),
    cursor: str | None = Query(default=None, max_length=36),
    actor: VerifiedOfficer = Depends(get_verified_officer),
    repository: Component02AssessmentRepository = Depends(get_assessment_repository),
):
    return _database_safe(lambda: _service(repository).list_history(
        case_id, actor, limit, cursor, status.value if status else None))


# Deliberately absent: /analysis, /submit, /gaps, /explanations and
# /recommendations. These operations must not be registered until the scoring
# contract/source readiness and validated identity integration are approved.
