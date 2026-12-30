"""FastAPI routes for PostgreSQL banking persistence (officers, loan cases, assessments, audit)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any
from urllib.parse import quote_plus

from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import create_engine, desc, func, or_, text

from frontend.api.db import (
    API_DIR,
    AuditLog,
    ComponentAssessment,
    LoanCase,
    Notification,
    Officer,
    UnderwritingDecision,
    get_db_status,
    get_session,
    hash_password,
    init_db,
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


class ConfigureDbPayload(BaseModel):
    host: str = "127.0.0.1"
    port: int = 5433
    database: str = "finsight_banking"
    username: str = "postgres"
    password: str


@router.post("/configure")
def configure_postgres(payload: ConfigureDbPayload) -> dict[str, Any]:
    encoded_user = quote_plus(payload.username.strip())
    encoded_pass = quote_plus(payload.password)
    url = (
        f"postgresql+psycopg2://{encoded_user}:{encoded_pass}"
        f"@{payload.host.strip()}:{int(payload.port)}/{payload.database.strip()}"
    )
    try:
        test_engine = create_engine(
            url,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 4},
            future=True,
        )
        with test_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        test_engine.dispose()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Connection failed: {exc}") from exc

    env_path = Path(API_DIR) / ".env"
    env_path.write_text(f"FINSIGHT_DATABASE_URL={url}\n", encoding="utf-8")
    init_db()
    return banking_db_status()


class LoginPayload(BaseModel):
    officer_id: str
    email: str
    password: str
    portal: str = "officer"  # 'officer' | 'admin'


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
            raise HTTPException(status_code=401, detail="Invalid ID, email, or password.")
        if not officer.is_active:
            raise HTTPException(status_code=403, detail="Account is disabled by administrator.")
        if payload.portal == "admin" and officer.role != "Admin":
            raise HTTPException(status_code=403, detail="Admin privileges required for Admin portal.")
        if payload.portal == "officer" and officer.role == "Admin":
            raise HTTPException(
                status_code=403,
                detail="This is an Admin account. Please sign in via the Admin tab.",
            )

        return {
            "officer": {
                "officer_id": officer.officer_id,
                "email": officer.email,
                "full_name": officer.full_name,
                "branch_code": officer.branch_code,
                "role": officer.role,
            }
        }


@router.get("/auth/me")
def get_current_officer(x_officer_id: str | None = Header(default=None)) -> dict[str, Any]:
    if not x_officer_id:
        raise HTTPException(status_code=401, detail="Officer authentication header missing.")
    with _require_session() as session:
        officer = session.get(Officer, x_officer_id.strip())
        if officer is None:
            raise HTTPException(status_code=404, detail="Officer account not found.")
        if not officer.is_active:
            raise HTTPException(status_code=403, detail="Account is disabled by administrator.")
        return {
            "officer": {
                "officer_id": officer.officer_id,
                "email": officer.email,
                "full_name": officer.full_name,
                "branch_code": officer.branch_code,
                "role": officer.role,
            }
        }


def _require_admin(session, x_officer_id: str | None) -> Officer:
    if not x_officer_id:
        raise HTTPException(status_code=401, detail="Admin authentication header missing.")
    admin = session.get(Officer, x_officer_id.strip())
    if admin is None or not admin.is_active or admin.role != "Admin":
        raise HTTPException(status_code=403, detail="Admin authorization required.")
    return admin


@router.get("/admin/officers")
def list_officers_admin(x_officer_id: str | None = Header(default=None)) -> dict[str, Any]:
    with _require_session() as session:
        _require_admin(session, x_officer_id)
        rows = session.query(Officer).order_by(Officer.created_at.desc()).all()
        return {
            "officers": [
                {
                    "officer_id": o.officer_id,
                    "email": o.email,
                    "full_name": o.full_name,
                    "branch_code": o.branch_code,
                    "role": o.role,
                    "is_active": o.is_active,
                    "created_at": o.created_at.isoformat(),
                }
                for o in rows
            ]
        }


class AdminCreateOfficerPayload(BaseModel):
    officer_id: str | None = None
    email: str
    full_name: str
    branch_code: str = "HQ-001"
    role: str = "Credit Decision Officer"
    password: str


def _generate_unique_officer_id(session) -> str:
    """Generate the next unique BO-XXXX officer identifier."""
    existing_ids = {row[0] for row in session.query(Officer.officer_id).all()}
    max_num = 1042
    for oid in existing_ids:
        if oid.startswith("BO-"):
            tail = oid[3:]
            if tail.isdigit():
                max_num = max(max_num, int(tail))
    candidate_num = max_num + 1
    while f"BO-{candidate_num}" in existing_ids:
        candidate_num += 1
    return f"BO-{candidate_num}"


@router.get("/admin/next-officer-id")
def admin_next_officer_id(x_officer_id: str | None = Header(default=None)) -> dict[str, str]:
    with _require_session() as session:
        _require_admin(session, x_officer_id)
        return {"officer_id": _generate_unique_officer_id(session)}


@router.post("/admin/officers")
def admin_create_officer(
    payload: AdminCreateOfficerPayload,
    x_officer_id: str | None = Header(default=None),
) -> dict[str, Any]:
    if len(payload.password) < 6:
        raise HTTPException(status_code=422, detail="Temporary password must be at least 6 characters.")
    if payload.role == "Admin":
        raise HTTPException(status_code=422, detail="Admin portal creates Bank Officer accounts only.")

    email_clean = payload.email.strip().lower()
    if "@" not in email_clean:
        email_clean = f"{email_clean}@finsightbank.com"
    elif not email_clean.endswith("@finsightbank.com"):
        raise HTTPException(
            status_code=422,
            detail="Officer email must use the @finsightbank.com domain (e.g. officer@finsightbank.com).",
        )

    with _require_session() as session:
        admin = _require_admin(session, x_officer_id)
        chosen_id = (payload.officer_id or "").strip()
        if not chosen_id or chosen_id.upper() == "AUTO":
            chosen_id = _generate_unique_officer_id(session)

        existing = (
            session.query(Officer)
            .filter(
                or_(
                    Officer.officer_id == chosen_id,
                    Officer.email == email_clean,
                )
            )
            .first()
        )
        if existing is not None:
            if existing.email == email_clean:
                raise HTTPException(
                    status_code=409,
                    detail="An account with that Bank Email already exists.",
                )
            chosen_id = _generate_unique_officer_id(session)

        officer = Officer(
            officer_id=chosen_id,
            email=email_clean,
            full_name=payload.full_name.strip(),
            branch_code=payload.branch_code.strip() or "HQ-001",
            role=payload.role.strip() or "Credit Decision Officer",
            password_hash=hash_password(payload.password),
            is_active=True,
        )
        session.add(officer)
        session.add(
            AuditLog(
                case_id=None,
                officer_id=admin.officer_id,
                action="ADMIN_CREATE_OFFICER",
                details=f"Provisioned officer {officer.officer_id} ({officer.email}) for branch {officer.branch_code}.",
            )
        )
        session.commit()
        return {
            "officer": {
                "officer_id": officer.officer_id,
                "email": officer.email,
                "full_name": officer.full_name,
                "branch_code": officer.branch_code,
                "role": officer.role,
                "is_active": officer.is_active,
                "created_at": officer.created_at.isoformat(),
            }
        }


class ToggleStatusPayload(BaseModel):
    is_active: bool


@router.patch("/admin/officers/{officer_id}/status")
def admin_toggle_officer_status(
    officer_id: str,
    payload: ToggleStatusPayload,
    x_officer_id: str | None = Header(default=None),
) -> dict[str, Any]:
    with _require_session() as session:
        admin = _require_admin(session, x_officer_id)
        target = session.get(Officer, officer_id.strip())
        if target is None:
            raise HTTPException(status_code=404, detail="Officer not found.")
        if target.officer_id == admin.officer_id:
            raise HTTPException(status_code=422, detail="Cannot disable your own active Admin account.")
        target.is_active = bool(payload.is_active)
        session.add(
            AuditLog(
                case_id=None,
                officer_id=admin.officer_id,
                action="ADMIN_UPDATE_STATUS",
                details=f"Set {target.officer_id} is_active={target.is_active}.",
            )
        )
        session.commit()
        return {"officer_id": target.officer_id, "is_active": target.is_active}


class UpdateTitlePayload(BaseModel):
    title: str = ""


@router.patch("/admin/officers/{officer_id}/title")
def admin_update_officer_title(
    officer_id: str,
    payload: UpdateTitlePayload,
    x_officer_id: str | None = Header(default=None),
) -> dict[str, Any]:
    clean_title = payload.title.strip()
    if clean_title not in {"", "Mr.", "Ms."}:
        raise HTTPException(status_code=422, detail="Title must be 'Mr.', 'Ms.', or empty.")
    with _require_session() as session:
        admin = _require_admin(session, x_officer_id)
        target = session.get(Officer, officer_id.strip())
        if target is None:
            raise HTTPException(status_code=404, detail="Officer not found.")
        base_name = re.sub(r"^(mr|ms|mrs|dr)(?:\.\s*|\s+)", "", target.full_name.strip(), flags=re.IGNORECASE).strip()
        target.full_name = f"{clean_title} {base_name}".strip() if clean_title else base_name
        session.add(
            AuditLog(
                case_id=None,
                officer_id=admin.officer_id,
                action="ADMIN_UPDATE_TITLE",
                details=f"Updated {target.officer_id} name to '{target.full_name}'.",
            )
        )
        session.commit()
        return {"officer_id": target.officer_id, "full_name": target.full_name}


class ResetPasswordPayload(BaseModel):
    new_password: str


@router.post("/admin/officers/{officer_id}/reset-password")
def admin_reset_officer_password(
    officer_id: str,
    payload: ResetPasswordPayload,
    x_officer_id: str | None = Header(default=None),
) -> dict[str, Any]:
    if len(payload.new_password) < 6:
        raise HTTPException(status_code=422, detail="New password must be at least 6 characters.")
    with _require_session() as session:
        admin = _require_admin(session, x_officer_id)
        target = session.get(Officer, officer_id.strip())
        if target is None:
            raise HTTPException(status_code=404, detail="Officer not found.")
        target.password_hash = hash_password(payload.new_password)
        session.add(
            AuditLog(
                case_id=None,
                officer_id=admin.officer_id,
                action="ADMIN_RESET_PASSWORD",
                details=f"Reset temporary password for {target.officer_id}.",
            )
        )
        session.commit()
        return {"officer_id": target.officer_id, "status": "password_updated"}


@router.delete("/admin/officers/{officer_id}")
def admin_delete_officer(
    officer_id: str,
    x_officer_id: str | None = Header(default=None),
) -> dict[str, Any]:
    with _require_session() as session:
        admin = _require_admin(session, x_officer_id)
        target = session.get(Officer, officer_id.strip())
        if target is None:
            raise HTTPException(status_code=404, detail="Officer not found.")
        if target.officer_id == admin.officer_id or target.role == "Admin":
            raise HTTPException(status_code=422, detail="Admin accounts cannot be removed.")

        # Preserve historical loan records while clearing foreign-key references
        session.query(LoanCase).filter(LoanCase.assigned_officer_id == target.officer_id).update(
            {LoanCase.assigned_officer_id: None}, synchronize_session=False
        )
        session.query(ComponentAssessment).filter(
            ComponentAssessment.assessed_by == target.officer_id
        ).update({ComponentAssessment.assessed_by: None}, synchronize_session=False)
        session.query(UnderwritingDecision).filter(
            UnderwritingDecision.officer_id == target.officer_id
        ).update({UnderwritingDecision.officer_id: None}, synchronize_session=False)
        session.query(Notification).filter(Notification.created_by == target.officer_id).update(
            {Notification.created_by: None}, synchronize_session=False
        )

        removed_id = target.officer_id
        removed_email = target.email
        session.delete(target)
        session.add(
            AuditLog(
                case_id=None,
                officer_id=admin.officer_id,
                action="ADMIN_DELETE_OFFICER",
                details=f"Removed officer account {removed_id} ({removed_email}) from PostgreSQL.",
            )
        )
        session.commit()
        return {"deleted": removed_id}


def _serialize_notification(n: Notification) -> dict[str, Any]:
    return {
        "notification_id": n.notification_id,
        "title": n.title,
        "detail": n.detail,
        "target_officer_id": n.target_officer_id,
        "priority": n.priority,
        "created_by": n.created_by,
        "is_active": n.is_active,
        "created_at": n.created_at.isoformat(),
    }


@router.get("/notifications")
def list_active_notifications(officer_id: str | None = Query(None)) -> dict[str, Any]:
    with _require_session() as session:
        query = session.query(Notification).filter(Notification.is_active.is_(True))
        if officer_id and officer_id.strip():
            query = query.filter(
                or_(
                    Notification.target_officer_id.is_(None),
                    Notification.target_officer_id == officer_id.strip(),
                )
            )
        rows = query.order_by(desc(Notification.created_at), desc(Notification.notification_id)).limit(30).all()
        return {"notifications": [_serialize_notification(n) for n in rows]}


@router.get("/admin/notifications")
def admin_list_notifications(x_officer_id: str | None = Header(default=None)) -> dict[str, Any]:
    with _require_session() as session:
        _require_admin(session, x_officer_id)
        rows = (
            session.query(Notification)
            .order_by(desc(Notification.created_at), desc(Notification.notification_id))
            .limit(100)
            .all()
        )
        return {"notifications": [_serialize_notification(n) for n in rows]}


class CreateNotificationPayload(BaseModel):
    title: str
    detail: str
    target_officer_id: str | None = None
    priority: str = "info"


@router.post("/admin/notifications")
def admin_create_notification(
    payload: CreateNotificationPayload,
    x_officer_id: str | None = Header(default=None),
) -> dict[str, Any]:
    if payload.priority not in ("info", "important", "urgent"):
        raise HTTPException(status_code=422, detail="Priority must be info, important, or urgent.")
    target = (payload.target_officer_id or "").strip()
    target_val = None if not target or target.upper() == "ALL" else target

    with _require_session() as session:
        admin = _require_admin(session, x_officer_id)
        note = Notification(
            title=payload.title.strip(),
            detail=payload.detail.strip(),
            target_officer_id=target_val,
            priority=payload.priority,
            created_by=admin.officer_id,
            is_active=True,
        )
        session.add(note)
        session.add(
            AuditLog(
                case_id=None,
                officer_id=admin.officer_id,
                action="ADMIN_CREATE_NOTIFICATION",
                details=f"Published notification '{note.title}' to {target_val or 'ALL'}.",
            )
        )
        session.commit()
        return {"notification": _serialize_notification(note)}


@router.patch("/admin/notifications/{notification_id}/status")
def admin_toggle_notification(
    notification_id: int,
    payload: ToggleStatusPayload,
    x_officer_id: str | None = Header(default=None),
) -> dict[str, Any]:
    with _require_session() as session:
        admin = _require_admin(session, x_officer_id)
        note = session.get(Notification, notification_id)
        if note is None:
            raise HTTPException(status_code=404, detail="Notification not found.")
        note.is_active = bool(payload.is_active)
        session.add(
            AuditLog(
                case_id=None,
                officer_id=admin.officer_id,
                action="ADMIN_UPDATE_NOTIFICATION",
                details=f"Set notification #{notification_id} is_active={note.is_active}.",
            )
        )
        session.commit()
        return {"notification": _serialize_notification(note)}


@router.delete("/admin/notifications/{notification_id}")
def admin_delete_notification(
    notification_id: int,
    x_officer_id: str | None = Header(default=None),
) -> dict[str, Any]:
    with _require_session() as session:
        admin = _require_admin(session, x_officer_id)
        note = session.get(Notification, notification_id)
        if note is None:
            raise HTTPException(status_code=404, detail="Notification not found.")
        session.delete(note)
        session.add(
            AuditLog(
                case_id=None,
                officer_id=admin.officer_id,
                action="ADMIN_DELETE_NOTIFICATION",
                details=f"Deleted notification #{notification_id} ({note.title}).",
            )
        )
        session.commit()
        return {"deleted": notification_id}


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
    if payload.component_code not in ("CR_01", "FI_02", "C02_V1", "MR_03", "FC_04"):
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


@router.delete("/cases/{applicant_reference}")
def cancel_loan_case(
    applicant_reference: str,
    x_officer_id: str | None = Header(default=None),
) -> dict[str, Any]:
    ref = applicant_reference.strip()
    with _require_session() as session:
        case = session.query(LoanCase).filter(LoanCase.applicant_reference == ref).first()
        if case is None:
            return {"deleted": ref, "status": "not_found"}
        officer_id = x_officer_id.strip() if x_officer_id else None
        if officer_id and session.get(Officer, officer_id) is None:
            officer_id = None
        session.delete(case)
        session.add(
            AuditLog(
                case_id=None,
                officer_id=officer_id,
                action="CANCEL_LOAN_CASE",
                details=f"Cancelled incomplete loan case {ref}.",
            )
        )
        session.commit()
        return {"deleted": ref, "status": "deleted"}
