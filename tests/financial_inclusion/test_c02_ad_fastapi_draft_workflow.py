"""FastAPI tests for the fail-closed, draft-only Component 02 workflow."""
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.financial_inclusion.application.schemas import VerifiedOfficer
from backend.src.financial_inclusion.application.validation import (
    BLOCKED_SOURCE_FIELDS, normalize_response_keys, validate_responses,
)
from frontend.api.db import Base, Component02Assessment
from frontend.api.routes_component02 import (
    get_assessment_repository, get_verified_officer, router,
)

FORM_VERSION = "2O-Y-v2.0"
CONTRACT_VERSION = "2O-AD-v1.0"
ACTOR = VerifiedOfficer(officer_id="OFF-1", role="Credit Decision Officer", branch_code="BR-1")


class FakeRepository:
    def __init__(self):
        self.cases = {
            101: SimpleNamespace(case_id=101, assigned_officer_id="OFF-1"),
            202: SimpleNamespace(case_id=202, assigned_officer_id="OFF-2"),
        }
        self.rows = {}
        self.audit = []

    def get_case(self, case_id):
        return self.cases.get(case_id)

    def get(self, assessment_id):
        return self.rows.get(assessment_id)

    def get_by_client_request_id(self, officer_id, request_id):
        return next((row for row in self.rows.values()
                     if row.created_by_officer_id == officer_id
                     and row.client_request_id == request_id), None)

    def create(self, values, actor_id):
        now = datetime.now(timezone.utc)
        row = SimpleNamespace(**values, created_by_officer_id=actor_id,
            created_at=now, updated_at=now, revision=1)
        self.rows[row.assessment_id] = row
        self.audit.append(("C02_DRAFT_CREATED", row.assessment_id, actor_id))
        return row

    def update_draft(self, row, expected_revision, responses, actor_id):
        if row.revision != expected_revision:
            from fastapi import HTTPException
            raise HTTPException(409, detail={"code": "revision_conflict"})
        row.responses_json = responses
        row.revision += 1
        row.status = "DRAFT"
        row.validation_json = {}
        row.updated_at = datetime.now(timezone.utc)
        self.audit.append(("C02_DRAFT_UPDATED", row.assessment_id, actor_id))
        return row

    def set_validation(self, row, expected_revision, status, validation, actor_id):
        row.status = status
        row.validation_json = validation
        row.updated_at = datetime.now(timezone.utc)
        self.audit.append((f"C02_STATUS_{status}", row.assessment_id, actor_id))
        return row

    def history(self, case_id, limit, cursor=None, status=None):
        rows = [r for r in self.rows.values() if r.case_id == case_id and (status is None or r.status == status)]
        rows.sort(key=lambda r: (r.created_at, r.assessment_id), reverse=True)
        if cursor:
            marker = self.rows.get(cursor)
            if marker is None or marker.case_id != case_id:
                from fastapi import HTTPException
                raise HTTPException(422, detail={"code": "invalid_cursor"})
            rows = [r for r in rows if (r.created_at, r.assessment_id) < (marker.created_at, marker.assessment_id)]
        more = len(rows) > limit
        rows = rows[:limit]
        return rows, rows[-1].assessment_id if more and rows else None


@pytest.fixture
def setup_api():
    app = FastAPI()
    app.include_router(router)
    repo = FakeRepository()
    app.dependency_overrides[get_verified_officer] = lambda: ACTOR
    app.dependency_overrides[get_assessment_repository] = lambda: repo
    with TestClient(app) as client:
        yield client, repo, app
    app.dependency_overrides.clear()


def create_body(responses=None, case_id=101, form_version=FORM_VERSION):
    return {"case_id": case_id, "form_schema_version": form_version,
            "responses": responses or {}}


def test_create_retrieve_update_and_history_draft(setup_api):
    client, repo, _ = setup_api
    created = client.post("/api/financial-inclusion/assessments", json=create_body({
        "Q_CON1": {"state": "ANSWERED", "code": 1},
        "con9": {"state": "ANSWERED", "code": 1},
        "con12": {"state": "NOT_ASKED"},
    }))
    assert created.status_code == 201
    body = created.json()
    assert body["status"] == "DRAFT" and body["revision"] == 1
    assert "Q_CON1" not in body["responses"] and body["responses"]["con1"]["code"] == 1
    assessment_id = body["assessment_id"]
    assert client.get(f"/api/financial-inclusion/assessments/{assessment_id}").status_code == 200
    updated = client.patch(f"/api/financial-inclusion/assessments/{assessment_id}", json={
        "expected_revision": 1, "responses": {"con12": {"state": "ANSWERED", "code": 1}}})
    assert updated.status_code == 200 and updated.json()["revision"] == 2
    history = client.get("/api/financial-inclusion/cases/101/assessments?limit=10")
    assert history.status_code == 200 and len(history.json()["assessments"]) == 1
    assert repo.audit and all("code" not in event[0] for event in repo.audit)


def test_unknown_assessment_and_optimistic_revision_conflict(setup_api):
    client, _, _ = setup_api
    assert client.get(f"/api/financial-inclusion/assessments/{uuid4()}").status_code == 404
    created = client.post("/api/financial-inclusion/assessments", json=create_body()).json()
    assessment_id = created["assessment_id"]
    assert client.patch(f"/api/financial-inclusion/assessments/{assessment_id}", json={
        "expected_revision": 9, "responses": {}}).status_code == 409


def test_invalid_status_transition_is_rejected(setup_api):
    client, repo, _ = setup_api
    created = client.post("/api/financial-inclusion/assessments", json=create_body()).json()
    row = repo.rows[created["assessment_id"]]
    row.status = "ANALYZED"
    assessment_id = created["assessment_id"]
    patch = client.patch(f"/api/financial-inclusion/assessments/{assessment_id}", json={
        "expected_revision": 1, "responses": {}})
    validation = client.post(f"/api/financial-inclusion/assessments/{assessment_id}/validate")
    assert patch.status_code == 409 and validation.status_code == 409


def test_unverified_identity_fails_closed_and_header_spoof_does_not_authorize():
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post("/api/financial-inclusion/assessments",
            headers={"X-Officer-Id": "OFF-1"}, json=create_body())
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "verified_auth_provider_unavailable"

    app = FastAPI(); app.include_router(router); repo = FakeRepository()
    app.dependency_overrides[get_verified_officer] = lambda: ACTOR
    app.dependency_overrides[get_assessment_repository] = lambda: repo
    with TestClient(app) as client:
        response = client.post("/api/financial-inclusion/assessments",
            headers={"X-Officer-Id": "OFF-2"}, json=create_body(case_id=202))
    app.dependency_overrides.clear()
    assert response.status_code == 403


def test_case_access_and_body_officer_spoof_are_rejected(setup_api):
    client, repo, _ = setup_api
    assert client.post("/api/financial-inclusion/assessments", json=create_body(case_id=202)).status_code == 403
    response = client.post("/api/financial-inclusion/assessments", json={
        **create_body(), "officer_id": "OFF-2"})
    assert response.status_code == 422

    other = SimpleNamespace(assessment_id=str(uuid4()), case_id=202, status="DRAFT",
        form_schema_version=FORM_VERSION, assessment_contract_version=CONTRACT_VERSION,
        revision=1, created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
        responses_json={}, validation_json={})
    repo.rows[other.assessment_id] = other
    assert client.get(f"/api/financial-inclusion/assessments/{other.assessment_id}").status_code == 403
    assert client.get("/api/financial-inclusion/cases/202/assessments").status_code == 403


def test_code_domains_unknown_questions_and_schema_versions(setup_api):
    client, _, _ = setup_api
    assert client.post("/api/financial-inclusion/assessments", json=create_body({
        "not_a_question": {"state": "ANSWERED", "code": 1}})).status_code == 422
    assert client.post("/api/financial-inclusion/assessments", json=create_body({
        "con18": {"state": "ANSWERED", "code": 8}})).status_code == 422
    assert client.post("/api/financial-inclusion/assessments", json=create_body({
        "receive_wages": {"state": "ANSWERED", "code": 1}})).status_code == 422
    version_mismatch = client.post("/api/financial-inclusion/assessments", json=create_body(form_version="2O-Y-v9.0"))
    assert version_mismatch.status_code == 409


def test_states_preserved_and_conditional_routing_validated(setup_api):
    client, _, _ = setup_api
    create = client.post("/api/financial-inclusion/assessments", json=create_body({
        "con1": {"state": "DONT_KNOW"}, "con9": {"state": "NOT_ASKED"},
        "con12": {"state": "NOT_APPLICABLE"}, "con18": {"state": "REFUSED"},
        "con19": {"state": "MISSING"},
    }))
    assert create.status_code == 201
    states = {k: v["state"] for k, v in create.json()["responses"].items()}
    assert states["con1"] == "DONT_KNOW" and states["con9"] == "NOT_ASKED"
    assert states["con12"] == "NOT_APPLICABLE" and states["con18"] == "REFUSED"
    assert states["con19"] == "MISSING"

    routed = client.post("/api/financial-inclusion/assessments", json=create_body({
        "con1": {"state": "ANSWERED", "code": 2},
        "con9": {"state": "ANSWERED", "code": 1},
    })).json()
    readiness = client.post(f"/api/financial-inclusion/assessments/{routed['assessment_id']}/validate").json()
    assert readiness["status"] == "VALIDATION_FAILED"
    assert "con9" in readiness["conditional_routing_errors"]
    assert readiness["can_analyze"] is False and readiness["can_submit"] is False


def test_missing_fields_and_source_blockers_prevent_analysis(setup_api):
    client, _, _ = setup_api
    draft = client.post("/api/financial-inclusion/assessments", json=create_body({
        "con1": {"state": "MISSING"}})).json()
    readiness = client.post(f"/api/financial-inclusion/assessments/{draft['assessment_id']}/validate").json()
    assert readiness["status"] == "VALIDATION_FAILED"
    assert "receive_wages" in readiness["missing_required_fields"]
    assert readiness["source_definition_blockers"] == list(BLOCKED_SOURCE_FIELDS)
    assert readiness["can_analyze"] is False
    paths = {route.path for route in setup_api[2].routes}
    assert not any(path.endswith(("/analysis", "/submit", "/gaps", "/explanations", "/recommendations")) for path in paths)

    explicit_missing = {key: {"state": "MISSING"} for key in (
        "con1", "internet_use", "con9", "con12", "account", "account_mob", "fin2",
        "anydigpayment", "pay_utilities", "receive_wages", "receive_transfers",
        "domestic_remittances", "con18", "con19", "con21", "con23", "saved", "fin24a", "fin24b")}
    draft2 = client.post("/api/financial-inclusion/assessments", json=create_body(explicit_missing)).json()
    ready2 = client.post(f"/api/financial-inclusion/assessments/{draft2['assessment_id']}/validate").json()
    assert ready2["status"] == "BLOCKED_BY_SOURCE_DEFINITION"
    assert ready2["structurally_valid"] is True and ready2["valid"] is False
    assert ready2["can_analyze"] is False and ready2["can_submit"] is False


def test_no_sensitive_response_values_in_application_audit_logs(setup_api, caplog):
    client, repo, _ = setup_api
    client.post("/api/financial-inclusion/assessments", json=create_body({
        "con1": {"state": "ANSWERED", "code": 1},
        "con9": {"state": "ANSWERED", "code": 2},
    }))
    assert "con9" not in caplog.text
    assert all(len(item) == 3 and item[1] for item in repo.audit)
    assert Component02Assessment.__tablename__ in Base.metadata.tables


def test_component01_routes_remain_registered():
    from frontend.api.server import app
    paths = {route.path for route in app.routes}
    assert "/api/credit-risk/datasets" in paths
    assert "/api/credit-risk/applicant/assess" in paths
    assert "/api/financial-inclusion/assessments" in paths
    # This existing read-only Component 01 route does not require a database.
    response = TestClient(app).get("/api/credit-risk/datasets")
    assert response.status_code == 200 and "datasets" in response.json()

