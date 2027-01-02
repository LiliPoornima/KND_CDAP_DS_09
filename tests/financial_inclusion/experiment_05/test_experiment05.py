import json
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.src.financial_inclusion.experiment_05 import api
from backend.src.financial_inclusion.experiment_05.direct import DATA,DEV,OUT,explain,frozen,DIMS
from backend.src.financial_inclusion.experiment_04.profiles import assess

app = FastAPI()
app.include_router(api.router)
client = TestClient(app)
BASE = "/api/component02/experiment-05"
A = dict.fromkeys(api.form()["fields"],1)
A.update(account=0,fin2=2,merchantpay_dig=0,con9=2,pay_utilities=2,receive_wages=4,
         receive_transfers=4,domestic_remittances=3,internet_use=0,saved=0)


def post(answers,**extras):
    return client.post(BASE+"/assess",json=dict(version="05.1",answers=answers,**extras))


def test_equivalence():
    assert len(client.get(BASE+"/form").json()["fields"])==17
    response = post(A,account_fin=0)
    assert response.status_code==200
    result = response.json()
    old = assess(A,frozen()[0])
    profile = result["profile"]
    assert not profile["recorded"] and profile["profile_id"]==old["profile"]
    assert profile["dimensions"]==old["dimensions"] and profile["top_gaps"]==old["top_gaps"]
    direct = profile["direct"]
    assert len(direct["distances"])==4
    assert direct["base"]+sum(direct["contributions"].values())==pytest.approx(direct["margin"])
    assert direct==post(A).json()["profile"]["direct"]
    support = result["assistance"]
    assert support["status"]=="predicted" and support["prediction"]==1
    s = support["shap"]
    assert s["base"]+sum(s["contributions"].values())==pytest.approx(s["output"])
    assert 1/(1+np.exp(-s["output"]))==pytest.approx(support["probability"])


def test_ties_and_order():
    model,cfg = frozen()
    x = dict.fromkeys(DIMS,.5)
    tie = {**model,"profiles":[dict(p,center=[i%2]*5) for i,p in enumerate(model["profiles"])]}
    r = explain(x,tie,cfg)
    assert r["assigned"]=="C02-P00" and r["alternative"]=="C02-P01"
    assert r["margin"]==0 and r["close"]
    assert explain(dict(reversed(list(x.items()))),model,cfg)==explain(x,model,cfg)


@pytest.mark.parametrize("code",[1,2,4])
def test_observation(code):
    s = post(A,account_fin=0,fin11_2=code).json()["assistance"]
    assert s["reported"]==code and s["prediction"] is None and s["shap"] is None


def test_independence():
    assert post(A,account_fin=1).status_code==422
    assert post(dict(A,account=1,fin2=1),account_fin=0).status_code==422
    assert post(A,account_fin=0).json()["assistance"]["eligible"]
    assert post(dict(A,account=1),account_fin=0).json()["assistance"]["eligible"]
    assert not post(dict(A,account=1),account_fin=1).json()["assistance"]["eligible"]
    assert post(A,fin11_2=1).status_code==422
    assert post(A,case_id=1).status_code==422
    assert post(dict(A,con1=2)).status_code==422
    assert post(A).json()["assistance"]["eligible"] is None
    assert post(dict(A,internet_use=1),account_fin=0).json()["assistance"]["status"]=="abstained"
    partial = post(dict(A,con18=None,con19=None),account_fin=0).json()
    assert partial["profile"]["direct"] is None and partial["assistance"]["status"]=="predicted"
    no_phone = dict(A,con1=2,con9=None,con12=None,con18=None,con19=None)
    result = post(no_phone,account_fin=0).json()
    assert result["profile"]["profile_id"] is None and result["profile"]["recommendations"]
    assert result["assistance"]["sufficient"] and result["assistance"]["status"]=="abstained"
    assert post(no_phone,account_fin=0,fin11_2=2).json()["assistance"]["status"]=="reported"


def test_optional_artifacts(monkeypatch):
    def missing():
        raise FileNotFoundError()
    monkeypatch.setattr(api,"support_model",missing)
    result = post(A,account_fin=0,fin11_2=2).json()
    assert result["profile"]["direct"] and result["assistance"]["status"]=="reported"


@pytest.mark.skipif(not (DATA/"manifest.csv").exists(),reason="Local research data")
def test_manifest():
    m = pd.read_csv(DATA/"manifest.csv",index_col=0)
    old = pd.read_csv(DEV/"split_manifest.csv",index_col=0)
    common = old.index.intersection(m.index)
    assert m.index.is_unique and m.loc[common,"split"].equals(old.loc[common,"split"])
    assert len(m)==21009 and (m.fold==-1).sum()==3027
    assert set(m.fold)=={-1,0,1,2,3,4}
    assert set(json.loads((OUT/"selection.json").read_bytes())["keys"])<=set(A)
