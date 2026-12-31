"""Synthetic scenarios only. No model training, holdout reads or database startup."""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.financial_inclusion.experiment_04 import assessment
from backend.src.financial_inclusion.experiment_04.contract import A, C, R, S, U, fields
from frontend.api.routes_component02_experiment04 import (
    router, get_verified_officer, get_assessment_repository,
)

BASE = "/api/component02/experiment-04"
FULL = dict.fromkeys(fields, 1)
FULL.update(fin24a=3, fin24b=4)


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def post(client, answers, path="/assess", **extra):
    return client.post(BASE+path, json=dict(scoring_schema_version="04.1", answers=answers, **extra))


def test_complete(client):
    assert len(client.get(BASE+"/form").json()["fields"]) == 17
    response = post(client, FULL)
    assert response.status_code == 200 and response.headers["Cache-Control"] == "no-store"
    result = response.json()
    assert result["profile_id"] == "C02-P03" and result["profile_name"]
    assert result["status"] == "complete" and not result["recommendations"]
    assert all(v["points"] == 100 for v in result["dimensions"].values())
    evidence = result["evidence"]
    assert evidence["margin"] == pytest.approx(evidence["next_distance"]-evidence["distance"])
    shap = evidence["shap"]
    assert shap["scale"] == "raw class logit"
    assert shap["base"]+sum(shap["contributions"].values()) == pytest.approx(shap["output"])


def test_action_order_and_skips(client):
    answers = dict(FULL, con9=2, internet_use=0, con12=4, account=0, fin2=2, con18=2,
                   con19=None, merchantpay_dig=0, pay_utilities=2, receive_wages=4,
                   receive_transfers=4, domestic_remittances=3, saved=0, fin24=7,
                   fin24a=None, fin24b=1)
    result = post(client, answers).json()
    assert result["profile_id"] == "C02-P00"
    assert result["applicable"] == 2 and len(result["excluded_activities"]) == 3
    actions = result["recommendations"]
    assert [a["dimension"] for a in actions[:2]] == result["top_gaps"] == [C,S]
    assert {a["dimension"] for a in actions} == {A,C,U,S,R}
    assert next(a for a in actions if a["dimension"] == U)["fields"] == ["pay_utilities"]
    assert all(a["reasons"] and a["gap_points"] > 0 for a in actions)


def test_partial(client):
    answers = dict(FULL, con1=2, con9=None, con12=None, con18=None, con19=None,
                   saved=None, receive_wages=5)
    r = post(client, answers, nonresponse={"saved":"refused","receive_wages":"unknown"}).json()
    assert r["status"] == "partial" and r["profile_id"] is r["evidence"] is None
    assert r["states"]["saved"] == "refused"
    for d in [C,S,U,R]:
        assert r["dimensions"][d]["points"] is None and r["dimensions"][d]["gap"] is None
    assert r["dimensions"][A]["points"] == 100
    assert [a["rule"] for a in r["recommendations"]] == ["assisted"]
    assert not post(client, {}).json()["recommendations"]


@pytest.mark.parametrize("key,value", [("con12",5),("age",32),("account",0),
                                        ("con18",2),("fin24",7),("con1",2),
                                        ("con1",True),("fin2","1")])
def test_invalid(client,key,value):
    assert post(client, {**FULL,key:value}).status_code == 422


def test_metadata(client):
    assert post(client,FULL,nonresponse={"saved":"unknown"}).status_code == 422
    assert post(client,FULL,customer_id="not-allowed").status_code == 422
    assert client.post(BASE+"/assess",json={"answers":FULL,"scoring_schema_version":"00"}).status_code == 422
    r = post(client,dict(FULL,con18=2,fin24=7))
    assert set(r.json()["detail"]["fields"]) == {"con19","fin24a"}


def test_cases(client):
    path = "/cases/5/assess"
    assert post(client,FULL,path).status_code == 503
    app = client.app
    actor = SimpleNamespace(role="officer", officer_id="tester")
    case = SimpleNamespace(assigned_officer_id="other")
    app.dependency_overrides[get_verified_officer] = lambda: actor
    app.dependency_overrides[get_assessment_repository] = lambda: SimpleNamespace(get_case=lambda i:case)
    assert post(client,FULL,path).status_code == 403
    case.assigned_officer_id = actor.officer_id
    assert post(client,FULL,path).json()["profile_id"] == "C02-P03"


def test_without_shap(client, monkeypatch):
    form, model, _ = assessment.release()
    monkeypatch.setattr(assessment, "release", lambda:(form, model, None))
    result = post(client,dict(FULL,con19=2,fin2=2)).json()
    assert result["profile_id"] and result["evidence"]["status"] == "unavailable"
    assert {r["rule"] for r in result["recommendations"]} == {"change_lock","access_preferences"}
