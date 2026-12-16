"""FastAPI routes for PostgreSQL banking persistence (officers, loan cases, assessments, audit)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import desc, func, or_

from frontend.api.db import (
    AuditLog,
    ComponentAssessment,
    LoanCase,
    Officer,
    UnderwritingDecision,
    get_db_status,
    get_session,
    hash_password,
    verify_password,
)
from frontend.api.utils import clean_value

router = APIRouter(prefix="/api/banking", tags=["banking-db"])


def _require_session():
    try:
        return get_session()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"PostgreSQL unavailable: {exc}",
        ) from exc


def _serialize_case_summary(session, case: LoanCase) -> dict[str, Any]:
    latest: dict[str, dict[str, Any]] = {}
    rows = (
        session.query(ComponentAssessment)
        .filter(ComponentAssessment.case_id == case.case_id)
        .order_by(desc(ComponentAssessment.created_at), desc(ComponentAssessment.assessment_id))
        .all()
    )
    for r in rows:
        if r.component_code not in latest:
            latest[r.component_code] = {
                "assessment_id": r.assessment_id,
                "component_code": r.component_code,
                "summary_label": r.summary_label,
                "score_numeric": r.score_numeric,
                "payload": clean_value(r.payload_json),
                "assessed_by": r.assessed_by,
                "created_at": r.created_at.isoformat(),
            }

    last_decision = (
        session.query(UnderwritingDecision)
        .filter(UnderwritingDecision.case_id == case.case_id)
        .order_by(desc(UnderwritingDecision.decided_at), desc(UnderwritingDecision.decision_id))
        .first()
    )

    return {
        "case_id": case.case_id,
        "applicant_reference": case.applicant_reference,
        "applicant_name": case.applicant_name,
        "requested_amount": case.requested_amount,
        "annual_income": case.annual_income,
        "status": case.status,
        "assigned_officer_id": case.assigned_officer_id,
        "created_at": case.created_at.isoformat(),
        "updated_at": case.updated_at.isoformat(),
        "assessments": latest,
        "latest_decision": (
            {
                "decision_id": last_decision.decision_id,
                "decision": last_decision.decision,
                "notes": last_decision.notes,
                "officer_id": last_decision.officer_id,
                "decided_at": last_decision.decided_at.isoformat(),
            }
            if last_decision
            else None
        ),
    }


@router.get("/status")
def banking_db_status() -> dict[str, Any]:
    status = get_db_status()
    counts = {"officers": 0, "loan_cases": 0, "assessments": 0, "decisions": 0}
    if status["connected"]:
        try:
            with get_session() as session:
                counts = {
                    "officers": int(session.query(func.count(Officer.officer_id)).scalar() or 0),
                    "loan_cases": int(session.query(func.count(LoanCase.case_id)).scalar() or 0),
                    "assessments": int(
                        session.query(func.count(ComponentAssessment.assessment_id)).scalar() or 0
                    ),
                    "decisions": int(
                        session.query(func.count(UnderwritingDecision.decision_id)).scalar() or 0
                    ),
                }
        except Exception as exc:
            status["connected"] = False
            status["error"] = str(exc)
    return {**status, "counts": counts}


class LoginPayload(BaseModel):
    officer_id: str
    email: str
    password: str


@router.post("/auth/login")
def login_officer(payload: LoginPayload) -> dict[str, Any]:
    with _require_session() as session:
        officer = (
            session.query(Officer)
            .filter(
                Officer.officer_id == payload.officer_id.strip(),
                Officer.email == payload.email.strip(),
            )
            .first()
        )
        if officer is None or not verify_password(payload.password, officer.password_hash):
            raise HTTPException(status_code=401, detail="Invalid Officer ID, email, or password.")
        if not officer.is_active:
            raise HTTPException(status_code=403, detail="Officer account is disabled.")

        return {
            "officer": {
                "officer_id": officer.officer_id,
                "email": officer.email,
                "full_name": officer.full_name,
                "branch_code": officer.branch_code,
                "role": officer.role,
            }
        }


class RegisterOfficerPayload(BaseModel):
    officer_id: str
    email: str
    full_name: str
    branch_code: str = "HQ-001"
    role: str = "Credit Decision Officer"
    password: str


@router.post("/auth/register")
def register_officer(payload: RegisterOfficerPayload) -> dict[str, Any]:
    if len(payload.password) < 6:
        raise HTTPException(status_code=422, detail="Password must be at least 6 characters.")
    with _require_session() as session:
        existing = (
            session.query(Officer)
            .filter(
                or_(
                    Officer.officer_id == payload.officer_id.strip(),
                    Officer.email == payload.email.strip(),
                )
            )
            .first()
        )
        if existing is not None:
            raise HTTPException(
                status_code=409,
                detail="An officer with that Officer ID or email already exists.",
            )
        officer = Officer(
            officer_id=payload.officer_id.strip(),
            email=payload.email.strip(),
            full_name=payload.full_name.strip(),
            branch_code=payload.branch_code.strip() or "HQ-001",
            role=payload.role.strip() or "Credit Decision Officer",
            password_hash=hash_password(payload.password),
            is_active=True,
        )
        session.add(officer)
        session.commit()
        return {
            "officer": {
                "officer_id": officer.officer_id,
                "email": officer.email,
                "full_name": officer.full_name,
                "branch_code": officer.branch_code,
                "role": officer.role,
            }
        }


@router.get("/cases")
def list_cases(
    status: str | None = Query(None),
    q: str | None = Query(None),
) -> dict[str, Any]:
    with _require_session() as session:
        query = session.query(LoanCase)
        if status and status != "All":
            query = query.filter(LoanCase.status == status)
        if q and q.strip():
            term = f"%{q.strip()}%"
            query = query.filter(
                or_(
                    LoanCase.applicant_reference.ilike(term),
                    LoanCase.applicant_name.ilike(term),
                )
            )
        cases = query.order_by(desc(LoanCase.updated_at), desc(LoanCase.case_id)).limit(100).all()
        return {"cases": [_serialize_case_summary(session, c) for c in cases]}


class CreateCasePayload(BaseModel):
    applicant_reference: str
    applicant_name: str | None = None
    requested_amount: float | None = None
    annual_income: float | None = None
    officer_id: str | None = None


@router.post("/cases")
def create_or_get_case(payload: CreateCasePayload) -> dict[str, Any]:
    ref = payload.applicant_reference.strip()
    if not ref:
        raise HTTPException(status_code=422, detail="Applicant reference is required.")

    with _require_session() as session:
        case = session.query(LoanCase).filter(LoanCase.applicant_reference == ref).first()
        if case is None:
            officer_id = payload.officer_id
            if officer_id and session.get(Officer, officer_id) is None:
                officer_id = None
            case = LoanCase(
                applicant_reference=ref,
                applicant_name=payload.applicant_name,
                requested_amount=payload.requested_amount,
                annual_income=payload.annual_income,
                status="Pending",
                assigned_officer_id=officer_id,
            )
            session.add(case)
            session.flush()
            session.add(
                AuditLog(
                    case_id=case.case_id,
                    officer_id=officer_id,
                    action="CASE_CREATED",
                    details=f"Loan case {ref} created.",
                )
            )
            session.commit()
        return {"case": _serialize_case_summary(session, case)}


@router.get("/cases/{applicant_reference}")
def get_case_detail(applicant_reference: str) -> dict[str, Any]:
    with _require_session() as session:
        case = (
            session.query(LoanCase)
            .filter(LoanCase.applicant_reference == applicant_reference.strip())
            .first()
        )
        if case is None:
            raise HTTPException(status_code=404, detail=f"Loan case {applicant_reference} not found.")

        decisions = (
            session.query(UnderwritingDecision)
            .filter(UnderwritingDecision.case_id == case.case_id)
            .order_by(desc(UnderwritingDecision.decided_at), desc(UnderwritingDecision.decision_id))
            .limit(20)
            .all()
        )
        logs = (
            session.query(AuditLog)
            .filter(AuditLog.case_id == case.case_id)
            .order_by(desc(AuditLog.created_at), desc(AuditLog.log_id))
            .limit(25)
            .all()
        )
        summary = _serialize_case_summary(session, case)
        summary["decision_history"] = [
            {
                "decision_id": d.decision_id,
                "officer_id": d.officer_id,
                "decision": d.decision,
                "notes": d.notes,
                "decided_at": d.decided_at.isoformat(),
            }
            for d in decisions
        ]
        summary["audit_logs"] = [
            {
                "log_id": l.log_id,
                "officer_id": l.officer_id,
                "action": l.action,
                "details": l.details,
                "created_at": l.created_at.isoformat(),
            }
            for l in logs
        ]
        return {"case": summary}


class SaveAssessmentPayload(BaseModel):
    component_code: str
    summary_label: str | None = None
    score_numeric: float | None = None
    payload_json: dict[str, Any] = {}
    officer_id: str | None = None
    requested_amount: float | None = None
    annual_income: float | None = None


@router.post("/cases/{applicant_reference}/assessments")
def save_case_assessment(applicant_reference: str, payload: SaveAssessmentPayload) -> dict[str, Any]:
    ref = applicant_reference.strip()
    if payload.component_code not in ("CR_01", "FI_02", "MR_03", "FC_04"):
        raise HTTPException(status_code=422, detail="Invalid component_code.")

    with _require_session() as session:
        officer_id = payload.officer_id
        if officer_id and session.get(Officer, officer_id) is None:
            officer_id = None

        case = session.query(LoanCase).filter(LoanCase.applicant_reference == ref).first()
        if case is None:
            case = LoanCase(
                applicant_reference=ref,
                requested_amount=payload.requested_amount,
                annual_income=payload.annual_income,
                status="In Review",
                assigned_officer_id=officer_id,
            )
            session.add(case)
            session.flush()
        else:
            if payload.requested_amount is not None:
                case.requested_amount = payload.requested_amount
            if payload.annual_income is not None:
                case.annual_income = payload.annual_income
            if case.status == "Pending":
                case.status = "In Review"
            case.updated_at = datetime.now(timezone.utc)

        assessment = ComponentAssessment(
            case_id=case.case_id,
            component_code=payload.component_code,
            summary_label=payload.summary_label,
            score_numeric=payload.score_numeric,
            payload_json=clean_value(payload.payload_json) or {},
            assessed_by=officer_id,
        )
        session.add(assessment)
        session.add(
            AuditLog(
                case_id=case.case_id,
                officer_id=officer_id,
                action=f"ASSESSMENT_{payload.component_code}",
                details=f"Recorded {payload.component_code}: {payload.summary_label or ''}",
            )
        )
        session.commit()
        return {"case": _serialize_case_summary(session, case)}


class SaveDecisionPayload(BaseModel):
    decision: str
    notes: str = ""
    officer_id: str | None = None


@router.post("/cases/{applicant_reference}/decision")
def save_case_decision(applicant_reference: str, payload: SaveDecisionPayload) -> dict[str, Any]:
    ref = applicant_reference.strip()
    status_map = {
        "Pending": "Pending",
        "Approve": "Approved",
        "Approve with Adjusted Terms": "Restructured",
        "Decline": "Declined",
    }
    next_status = status_map.get(payload.decision, payload.decision)

    with _require_session() as session:
        officer_id = payload.officer_id
        if officer_id and session.get(Officer, officer_id) is None:
            officer_id = None

        case = session.query(LoanCase).filter(LoanCase.applicant_reference == ref).first()
        if case is None:
            case = LoanCase(
                applicant_reference=ref,
                status=next_status,
                assigned_officer_id=officer_id,
            )
            session.add(case)
            session.flush()
        else:
            case.status = next_status
            case.updated_at = datetime.now(timezone.utc)

        dec = UnderwritingDecision(
            case_id=case.case_id,
            officer_id=officer_id,
            decision=payload.decision,
            notes=payload.notes,
        )
        session.add(dec)
        session.add(
            AuditLog(
                case_id=case.case_id,
                officer_id=officer_id,
                action="UNDERWRITING_DECISION",
                details=f"Decision set to '{payload.decision}'. {payload.notes}".strip(),
            )
        )
        session.commit()
        return {"case": _serialize_case_summary(session, case)}
