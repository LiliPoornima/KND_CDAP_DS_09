"""Experiment 04 scoring endpoints. No customer records are written."""
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Path, Response
from sqlalchemy.exc import SQLAlchemyError

from backend.src.financial_inclusion.application.service import authorize_case
from backend.src.financial_inclusion.experiment_04.assessment import (
    AssessmentResponse, InvalidAnswers, Request, release, run,
)
from .routes_component02 import get_assessment_repository, get_verified_officer
from .db import AuditLog, ComponentAssessment

router = APIRouter(prefix="/api/component02/experiment-04", tags=["Component 02 Experiment 04"])
LOG = logging.getLogger(__name__)


def artifacts():
    try:
        return release()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(503, detail="Experiment 04 release unavailable.") from exc


@router.get("/form")
def form():
    return artifacts()[0]


@router.post("/assess", response_model=AssessmentResponse)
def assess(request: Request, response: Response):
    """Stateless evaluation without a customer reference."""
    response.headers["Cache-Control"] = "no-store"
    artifacts()
    try:
        return run(request)
    except InvalidAnswers as exc:
        raise HTTPException(422, detail={"status":"invalid", "fields":exc.issues}) from exc


@router.post("/cases/{case_id}/assess", response_model=AssessmentResponse)
def assess_case(request: Request, response: Response, case_id: int = Path(gt=0),
                actor=Depends(get_verified_officer), repository=Depends(get_assessment_repository)):
    """Check existing case access without updating case, draft or lending records."""
    try:
        authorize_case(repository.get_case(case_id), actor)
    except SQLAlchemyError as exc:
        raise HTTPException(503, detail="Case verification unavailable.") from exc
    result = assess(request, response)
    LOG.info("assessment=%s case_access=verified", result["assessment_id"])
    return result


class RecordedAssessment(AssessmentResponse):
    recorded: bool
    case_id: int


@router.post("/cases/{case_id}/record", response_model=RecordedAssessment)
def record_case(request: Request, response: Response, case_id: int = Path(gt=0),
                actor=Depends(get_verified_officer), repository=Depends(get_assessment_repository)):
    """Record only an authorized, server-computed complete summary and its audit event."""
    result = assess_case(request, response, case_id, actor, repository)
    if result["partial"]:
        return dict(result, recorded=False, case_id=case_id)
    summary = {
        "experiment": "04", "assessmentId": result["assessment_id"],
        "modelVersion": result["model_version"], "profileName": result["profile_name"],
        "clusterId": result["profile_id"], "suggestedActionsCount": len(result["recommendations"]),
        "dimensionScores": {d: v["points"]/100 for d,v in result["dimensions"].items()},
    }
    session = repository.session
    try:
        case = repository.get_case(case_id)
        session.refresh(case, with_for_update=True)
        authorize_case(case, actor)
        case.updated_at = datetime.now(timezone.utc)
        session.add(ComponentAssessment(case_id=case_id, component_code="FI_02",
                                        assessed_by=actor.officer_id, payload_json=summary,
                                        summary_label=result["profile_name"]))
        session.add(AuditLog(case_id=case_id, officer_id=actor.officer_id,
                             action="ASSESSMENT_FI_02",
                             details=f"Experiment 04 assessment {result['assessment_id']}"))
        session.commit()
    except SQLAlchemyError as exc:
        session.rollback()
        raise HTTPException(503, detail="Step 2 could not be recorded.") from exc
    return dict(result, recorded=True, case_id=case_id)
