"""Isolated case persistence checks without touching customer data."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from frontend.api.routes_component02_experiment04 import (
    router, get_verified_officer, get_assessment_repository,
)
from backend.src.financial_inclusion.experiment_04.contract import fields

URL = "/api/component02/experiment-04/cases/7/record"
BODY = {"scoring_schema_version":"04.1","answers":dict.fromkeys(fields,1)}


@pytest.fixture
def recording():
    app = FastAPI()
    app.include_router(router)
    actor = SimpleNamespace(role="officer",officer_id="fixture")
    case = SimpleNamespace(case_id=7, assigned_officer_id="fixture",status="Pending")
    session = Mock()
    repo = SimpleNamespace(session=session,get_case=lambda key:case)
    app.dependency_overrides[get_verified_officer] = lambda:actor
    app.dependency_overrides[get_assessment_repository] = lambda:repo
    return TestClient(app), case, session


def test_recorded_summary(recording):
    client, case, session = recording
    result = client.post(URL,json=BODY).json()
    assert result["recorded"] and result["case_id"]==7
    session.commit.assert_called_once()
    summary, log = [call.args[0] for call in session.add.call_args_list]
    assert summary.component_code=="FI_02" and summary.case_id==7
    assert summary.payload_json["assessmentId"]==result["assessment_id"]
    assert "answers" not in summary.payload_json
    assert log.action=="ASSESSMENT_FI_02" and log.officer_id=="fixture"
    assert case.status=="Pending"


def test_failed_write(recording):
    client, _, session = recording
    session.commit.side_effect = SQLAlchemyError("fixture")
    assert client.post(URL,json=BODY).status_code==503
    session.rollback.assert_called_once()


def test_incomplete_or_forbidden(recording):
    client, case, session = recording
    partial = client.post(URL,json={**BODY,"answers":{"con1":2}}).json()
    assert partial["status"]=="partial" and partial["recorded"] is False
    case.assigned_officer_id="different"
    assert client.post(URL,json=BODY).status_code==403
    session.add.assert_not_called()
    session.commit.assert_not_called()
