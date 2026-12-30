"""Component 02 auth boundary, migration and SQLite integration tests.

The configured PostgreSQL endpoint is checked separately and may not be
available in development. SQLite here is an isolated integration substitute,
not evidence that PostgreSQL integration passed.
"""
from datetime import datetime, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.src.financial_inclusion.application.repository import Component02AssessmentRepository
from backend.src.financial_inclusion.application.schemas import VerifiedOfficer
from frontend.api import routes_banking
from frontend.api.db import (
    AuditLog,
    Component02Assessment,
    ComponentAssessment as LegacyComponentAssessment,
    LoanCase,
    Officer,
    UnderwritingDecision,
)
from frontend.api.migrations.runner import run_component02_migrations
from frontend.api.routes_component02 import get_assessment_repository, get_verified_officer, router

FORM_VERSION = "2O-Y-v2.0"


@compiles(JSONB, "sqlite")
def _sqlite_jsonb(_type, _compiler, **_kw):
    return "JSON"


@pytest.fixture
def sqlite_database():
    engine = create_engine(
        "sqlite+pysqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    # Keep the explicit migration, not metadata.create_all, responsible for C02.
    Officer.__table__.create(engine)
    LoanCase.__table__.create(engine)
    AuditLog.__table__.create(engine)
    assert run_component02_migrations(engine) == ["001_component02_assessments"]
    assert run_component02_migrations(engine) == []
    Factory = sessionmaker(bind=engine, expire_on_commit=False)
    with Factory.begin() as session:
        session.add_all([
            Officer(officer_id="OFF-1", email="one@test.invalid", full_name="Officer One",
                    branch_code="B1", role="Credit Decision Officer", password_hash="test-hash"),
            Officer(officer_id="OFF-2", email="two@test.invalid", full_name="Officer Two",
                    branch_code="B2", role="Credit Decision Officer", password_hash="test-hash"),
            Officer(officer_id="ADMIN", email="admin@test.invalid", full_name="Admin",
                    branch_code="HQ", role="Admin", password_hash="test-hash"),
        ])
        session.flush()
        session.add_all([
            LoanCase(case_id=101, applicant_reference="TEST-CASE-101", assigned_officer_id="OFF-1"),
            LoanCase(case_id=202, applicant_reference="TEST-CASE-202", assigned_officer_id="OFF-2"),
        ])
    try:
        yield engine, Factory
    finally:
        engine.dispose()


def make_client(factory, identity=None):
    app = FastAPI()
    app.include_router(router)
    if identity is not None:
        app.dependency_overrides[get_verified_officer] = lambda: identity

    def repository_dependency():
        session = factory()
        try:
            yield Component02AssessmentRepository(session)
        finally:
            session.close()

    app.dependency_overrides[get_assessment_repository] = repository_dependency
    return TestClient(app), app


def test_migration_is_repeatable_and_creates_integrity_controls(sqlite_database):
    engine, Factory = sqlite_database
    assert run_component02_migrations(engine) == []
    with engine.connect() as connection:
        indexes = {row[1] for row in connection.exec_driver_sql("PRAGMA index_list(component02_assessments)")}
        versions = connection.exec_driver_sql("SELECT version FROM schema_migrations").all()
    assert "uq_component02_officer_client_request" in indexes
    assert versions == [("001_component02_assessments",)]
    # A rejected foreign key write rolls back without leaving an assessment row.
    session = Factory()
    session.add(Component02Assessment(
        assessment_id="bad-case-row", case_id=999999, created_by_officer_id="OFF-1",
        status="DRAFT", form_schema_version=FORM_VERSION,
        assessment_contract_version="2O-AD-v1.0", revision=1,
        responses_json={}, validation_json={}, created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    ))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()
    assert session.get(Component02Assessment, "bad-case-row") is None
    session.close()


def test_real_repository_api_draft_revision_history_and_restart(sqlite_database):
    _, Factory = sqlite_database
    actor = VerifiedOfficer(officer_id="OFF-1", role="Credit Decision Officer", branch_code="B1")
    client, app = make_client(Factory, actor)
    body = {
        "case_id": 101,
        "form_schema_version": FORM_VERSION,
        "client_request_id": "req-stage-af-001",
        "responses": {"con1": {"state": "MISSING"}},
    }
    created = client.post("/api/financial-inclusion/assessments", json=body)
    assert created.status_code == 201
    assessment_id = created.json()["assessment_id"]
    duplicate = client.post("/api/financial-inclusion/assessments", json=body)
    assert duplicate.status_code == 201
    assert duplicate.json()["assessment_id"] == assessment_id

    updated = client.patch(f"/api/financial-inclusion/assessments/{assessment_id}", json={
        "expected_revision": 1,
        "responses": {"con9": {"state": "NOT_ASKED"}},
    })
    assert updated.status_code == 200 and updated.json()["revision"] == 2
    conflict = client.patch(f"/api/financial-inclusion/assessments/{assessment_id}", json={
        "expected_revision": 1, "responses": {},
    })
    assert conflict.status_code == 409
    readiness = client.post(f"/api/financial-inclusion/assessments/{assessment_id}/validate")
    assert readiness.status_code == 200
    assert readiness.json()["can_analyze"] is False
    assert readiness.json()["source_definition_blockers"] == ["receive_wages", "receive_transfers"]
    assert readiness.json()["revision"] == 2

    # A fresh SQLAlchemy session models an application restart against the same DB.
    with Factory() as session:
        persisted = session.get(Component02Assessment, assessment_id)
        assert persisted is not None and persisted.revision == 2
        assert persisted.responses_json["con9"]["state"] == "NOT_ASKED"
        actions = session.scalars(select(AuditLog.action).where(AuditLog.case_id == 101)).all()
        assert actions.count("C02_DRAFT_CREATED") == 1
        assert "C02_DRAFT_UPDATED" in actions
        assert "C02_STATUS_VALIDATION_FAILED" in actions
    history = client.get("/api/financial-inclusion/cases/101/assessments")
    assert history.status_code == 200
    assert len(history.json()["assessments"]) == 1
    assert history.json()["assessments"][0]["revision"] == 2
    client.close()
    app.dependency_overrides.clear()


def test_case_authorization_and_spoofed_identity_headers(sqlite_database):
    _, Factory = sqlite_database
    actor_one = VerifiedOfficer(officer_id="OFF-1", role="Credit Decision Officer", branch_code="B1")
    client, app = make_client(Factory, actor_one)
    denied_create = client.post("/api/financial-inclusion/assessments", headers={"X-Officer-Id": "OFF-2"}, json={
        "case_id": 202, "form_schema_version": FORM_VERSION,
    })
    assert denied_create.status_code == 403
    own = client.post("/api/financial-inclusion/assessments", headers={"X-Officer-Id": "OFF-2"}, json={
        "case_id": 101, "form_schema_version": FORM_VERSION,
    })
    assert own.status_code == 201
    assessment_id = own.json()["assessment_id"]
    assert client.get(f"/api/financial-inclusion/assessments/{assessment_id}").status_code == 200
    assert client.get("/api/financial-inclusion/cases/202/assessments").status_code == 403
    client.close()
    app.dependency_overrides.clear()

    actor_two = VerifiedOfficer(officer_id="OFF-2", role="Credit Decision Officer", branch_code="B2")
    second, second_app = make_client(Factory, actor_two)
    assert second.get(f"/api/financial-inclusion/assessments/{assessment_id}").status_code == 403
    assert second.patch(f"/api/financial-inclusion/assessments/{assessment_id}", json={
        "expected_revision": 1, "responses": {},
    }).status_code == 403
    assert second.post(f"/api/financial-inclusion/assessments/{assessment_id}/validate").status_code == 403
    assert second.get("/api/financial-inclusion/cases/101/assessments").status_code == 403
    second.close()
    second_app.dependency_overrides.clear()


def test_missing_verified_auth_fails_closed_even_when_header_is_present(sqlite_database):
    _, Factory = sqlite_database
    client, app = make_client(Factory, identity=None)
    response = client.post("/api/financial-inclusion/assessments", headers={"X-Officer-Id": "OFF-1"}, json={
        "case_id": 101, "form_schema_version": FORM_VERSION,
    })
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "verified_auth_provider_unavailable"
    client.close()
    app.dependency_overrides.clear()


def test_verified_admin_role_can_access_assigned_case(sqlite_database):
    _, Factory = sqlite_database
    admin = VerifiedOfficer(officer_id="ADMIN", role="Admin", branch_code="HQ")
    client, app = make_client(Factory, admin)
    assert client.get("/api/financial-inclusion/cases/101/assessments").status_code == 200
    assert client.get("/api/financial-inclusion/cases/202/assessments").status_code == 200
    client.close()
    app.dependency_overrides.clear()


def test_customer_assessment_payload_persists_separately_as_c02_v1(sqlite_database, monkeypatch):
    engine, Factory = sqlite_database
    LegacyComponentAssessment.__table__.create(engine)
    UnderwritingDecision.__table__.create(engine)
    monkeypatch.setattr(routes_banking, "get_session", lambda: Factory())
    app = FastAPI()
    app.include_router(routes_banking.router)
    client = TestClient(app)
    responses = {"con1": {"state": "MISSING"}, "con9": {"state": "NOT_ASKED"}}
    result = {"status": "partial_assessment", "dimension_scores": {"financial_access__score": None}}

    saved = client.post(
        "/api/banking/cases/TEST-CASE-101/assessments",
        json={
            "component_code": "C02_V1",
            "summary_label": "partial_assessment",
            "payload_json": {"sourceResponses": responses, "result": result},
            "officer_id": "OFF-1",
        },
    )
    assert saved.status_code == 200
    persisted = saved.json()["case"]["assessments"]["C02_V1"]["payload"]
    assert persisted == {"sourceResponses": responses, "result": result}
    assert "FI_02" not in saved.json()["case"]["assessments"]
    client.close()
