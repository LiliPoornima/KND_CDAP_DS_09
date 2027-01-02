"""PostgreSQL SQLAlchemy models and connection management for FinSight AI."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bcrypt
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    UniqueConstraint,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

API_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = API_DIR.parent.parent

DEFAULT_PG_URL = "postgresql+psycopg2://postgres:postgres@127.0.0.1:5433/finsight_banking"


def _read_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            values[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return values


def get_database_url() -> str:
    """Resolve PostgreSQL URL from environment or .env files."""
    for key in ("FINSIGHT_DATABASE_URL", "DATABASE_URL"):
        if os.environ.get(key):
            return os.environ[key]
    for env_path in (API_DIR / ".env", PROJECT_ROOT / ".env"):
        env_map = _read_env_file(env_path)
        for key in ("FINSIGHT_DATABASE_URL", "DATABASE_URL"):
            if env_map.get(key):
                return env_map[key]
    return DEFAULT_PG_URL


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


class Base(DeclarativeBase):
    pass


class Officer(Base):
    __tablename__ = "officers"

    officer_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    email: Mapped[str] = mapped_column(String(160), unique=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(160), nullable=False)
    branch_code: Mapped[str] = mapped_column(String(40), default="HQ-001", nullable=False)
    role: Mapped[str] = mapped_column(String(80), default="Credit Decision Officer", nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )


class LoanCase(Base):
    __tablename__ = "loan_cases"

    case_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    applicant_reference: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    applicant_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    requested_amount: Mapped[float | None] = mapped_column(Float, nullable=True)
    annual_income: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(48), default="Pending", nullable=False)
    assigned_officer_id: Mapped[str | None] = mapped_column(
        String(40), ForeignKey("officers.officer_id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )

    assessments: Mapped[list["ComponentAssessment"]] = relationship(
        back_populates="loan_case", cascade="all, delete-orphan"
    )
    decisions: Mapped[list["UnderwritingDecision"]] = relationship(
        back_populates="loan_case", cascade="all, delete-orphan"
    )


class ComponentAssessment(Base):
    __tablename__ = "component_assessments"

    assessment_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    case_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("loan_cases.case_id", ondelete="CASCADE"), nullable=False
    )
    component_code: Mapped[str] = mapped_column(String(16), nullable=False)
    summary_label: Mapped[str | None] = mapped_column(String(120), nullable=True)
    score_numeric: Mapped[float | None] = mapped_column(Float, nullable=True)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    assessed_by: Mapped[str | None] = mapped_column(
        String(40), ForeignKey("officers.officer_id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )

    loan_case: Mapped["LoanCase"] = relationship(back_populates="assessments")


class Component02Assessment(Base):
    """Versioned Component 02 draft and validation state (no model result)."""

    __tablename__ = "component02_assessments"
    __table_args__ = (
        UniqueConstraint(
            "created_by_officer_id", "client_request_id",
            name="uq_component02_officer_client_request",
        ),
    )

    assessment_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    case_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("loan_cases.case_id", ondelete="CASCADE"), nullable=False, index=True
    )
    created_by_officer_id: Mapped[str | None] = mapped_column(
        String(40), ForeignKey("officers.officer_id", ondelete="SET NULL"), nullable=True
    )
    branch_reference: Mapped[str | None] = mapped_column(String(40), nullable=True)
    status: Mapped[str] = mapped_column(String(40), nullable=False, default="DRAFT")
    form_schema_version: Mapped[str] = mapped_column(String(40), nullable=False)
    assessment_contract_version: Mapped[str] = mapped_column(String(40), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    responses_json: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    validation_json: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    client_request_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False, index=True
    )


class UnderwritingDecision(Base):
    __tablename__ = "underwriting_decisions"

    decision_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    case_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("loan_cases.case_id", ondelete="CASCADE"), nullable=False
    )
    officer_id: Mapped[str | None] = mapped_column(
        String(40), ForeignKey("officers.officer_id", ondelete="SET NULL"), nullable=True
    )
    decision: Mapped[str] = mapped_column(String(64), nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )

    loan_case: Mapped["LoanCase"] = relationship(back_populates="decisions")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    log_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    case_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("loan_cases.case_id", ondelete="CASCADE"), nullable=True
    )
    officer_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    action: Mapped[str] = mapped_column(String(80), nullable=False)
    details: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )


class Notification(Base):
    __tablename__ = "notifications"

    notification_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(160), nullable=False)
    detail: Mapped[str] = mapped_column(Text, nullable=False)
    target_officer_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    priority: Mapped[str] = mapped_column(String(24), default="info", nullable=False)
    created_by: Mapped[str | None] = mapped_column(
        String(40), ForeignKey("officers.officer_id", ondelete="SET NULL"), nullable=True
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )


_ENGINE: Engine | None = None
_SESSION_FACTORY: sessionmaker[Session] | None = None
_DB_STATE: dict[str, Any] = {
    "connected": False,
    "error": None,
    "database_url_masked": "",
}


def _mask_url(url: str) -> str:
    if "@" in url and "://" in url:
        head, tail = url.split("://", 1)
        creds, host = tail.split("@", 1)
        user = creds.split(":", 1)[0]
        return f"{head}://{user}:***@{host}"
    return url


def init_db() -> dict[str, Any]:
    """Initialize PostgreSQL connection, create schema tables, and seed demo officer."""
    global _ENGINE, _SESSION_FACTORY
    url = get_database_url()
    _DB_STATE["database_url_masked"] = _mask_url(url)

    try:
        engine = create_engine(
            url,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 3},
            future=True,
        )
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        # Component 02 has an explicit versioned migration. Keep the rest of
        # the legacy schema's existing create_all behavior unchanged.
        Base.metadata.create_all(
            engine,
            tables=[table for table in Base.metadata.sorted_tables
                    if table.name != "component02_assessments"],
        )
        from frontend.api.migrations.runner import run_component02_migrations

        run_component02_migrations(engine)
        factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

        with factory() as session:
            default_admin = session.get(Officer, "ADMIN-01")
            if default_admin is None:
                session.add(
                    Officer(
                        officer_id="ADMIN-01",
                        email="admin@finsightbank.com",
                        full_name="System Administrator",
                        branch_code="HQ-000",
                        role="Admin",
                        password_hash=hash_password("finsight-admin"),
                        is_active=True,
                    )
                )
                session.commit()

            default_officer = session.get(Officer, "BO-1042")
            if default_officer is None:
                session.add(
                    Officer(
                        officer_id="BO-1042",
                        email="officer@finsightbank.com",
                        full_name="Senior Credit Officer",
                        branch_code="HQ-001",
                        role="Credit Decision Officer",
                        password_hash=hash_password("finsight-officer"),
                        is_active=True,
                    )
                )
                session.commit()

            existing_case = (
                session.query(LoanCase)
                .filter(LoanCase.applicant_reference == "APP-2026-0418")
                .first()
            )
            if existing_case is None:
                case = LoanCase(
                    applicant_reference="APP-2026-0418",
                    applicant_name="Sample Thin-File Applicant",
                    requested_amount=450000.0,
                    annual_income=180000.0,
                    status="Pending",
                    assigned_officer_id="BO-1042",
                )
                session.add(case)
                session.flush()
                session.add(
                    AuditLog(
                        case_id=case.case_id,
                        officer_id="BO-1042",
                        action="CASE_INITIALIZED",
                        details="Starter loan case initialized in PostgreSQL.",
                    )
                )
                session.commit()

            if session.query(Notification).count() == 0:
                session.add_all(
                    [
                        Notification(
                            title="Credit Risk Cutoff Active",
                            detail="Home Credit screening threshold is calibrated at 10.0%.",
                            target_officer_id=None,
                            priority="info",
                            created_by="ADMIN-01",
                            is_active=True,
                        ),
                        Notification(
                            title="Underwriting Audit Reminder",
                            detail="Export PDF/CSV summaries for every finalized loan application.",
                            target_officer_id=None,
                            priority="important",
                            created_by="ADMIN-01",
                            is_active=True,
                        ),
                    ]
                )
                session.commit()

        _ENGINE = engine
        _SESSION_FACTORY = factory
        _DB_STATE["connected"] = True
        _DB_STATE["error"] = None
    except Exception as exc:
        _ENGINE = None
        _SESSION_FACTORY = None
        _DB_STATE["connected"] = False
        _DB_STATE["error"] = str(exc)

    return dict(_DB_STATE)


def get_db_status() -> dict[str, Any]:
    if not _DB_STATE["connected"]:
        init_db()
    return dict(_DB_STATE)


def get_session() -> Session:
    if _SESSION_FACTORY is None:
        status = init_db()
        if not status["connected"] or _SESSION_FACTORY is None:
            raise RuntimeError(status.get("error") or "PostgreSQL database is not connected.")
    return _SESSION_FACTORY()
