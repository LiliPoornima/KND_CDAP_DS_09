import json

import numpy as np
import pandas as pd
import pytest

from backend.src.financial_inclusion.experiment_04.explain import evidence, explain_assessment
from backend.src.financial_inclusion.experiment_04.contract import fields
from scripts.financial_inclusion.experiment_04.supervised import (
    DATA, DIMS, ID, LOCAL, REPORT, TEACHER, digest, teacher,
)

FROZEN = teacher()
LINEAR = json.loads((REPORT/"linear_shap.json").read_bytes())


def test_release_and_centers():
    assert LINEAR["teacher"] == digest(TEACHER)
    for profile in FROZEN["profiles"]:
        scores = dict(zip(DIMS, profile["center"]))
        out = evidence(scores, FROZEN, LINEAR)
        assert out["profile"] == profile["id"]
        assert out["distance"] == 0 < out["next_distance"]
        explanation = out["shap"]
        assert explanation["base"] + sum(explanation["contributions"].values()) == pytest.approx(
            explanation["output"])
        assert len(explanation["top"]) == 3
        for item in explanation["top"]:
            assert (item["contribution"] > 0) == (item["direction"] == "raises")


def test_fallback():
    scores = dict.fromkeys(DIMS, 1.)
    for artifact in [None, {"passed": True}, dict(LINEAR, passed=False),
                     dict(LINEAR, classes=LINEAR["classes"][::-1])]:
        out = evidence(scores, FROZEN, artifact)
        assert out["shap"] is None and out["status"] == "unavailable"
        assert sum(out["squared_distance"].values()) == pytest.approx(out["distance"]**2)
    out = evidence(scores, FROZEN, dict(LINEAR, intercept=[10000,0,0,0]))
    assert out["profile"] == "C02-P03" and out["status"] == "disagreement"
    assert out["shap"] is None
    partial = explain_assessment({"con1":2}, FROZEN, LINEAR)
    assert partial["partial"] and partial["evidence"] is None


@pytest.mark.skipif(not (LOCAL/"predictions.csv").exists(), reason="Run evaluation first")
def test_holdout_and_shap():
    folds = pd.read_csv(LOCAL/"folds.csv", index_col=ID)
    pred = pd.read_csv(LOCAL/"predictions.csv", index_col=ID)
    assert folds.fold.value_counts().tolist() == [10000]*5
    assert len(pred)==8525 and pred.index.intersection(folds.index).empty
    backgrounds = pd.read_csv(LOCAL/"backgrounds.csv")
    assert backgrounds.isin(folds.index).all().all()
    with np.load(LOCAL/"shap.npz") as shap:
        assert shap["values"].shape == (1000,5,4)
        assert list(shap["features"]) == DIMS and list(shap["classes"]) == LINEAR["classes"]
        assert pd.Index(shap["ids"]).isin(pred.index).all()
    raw = pd.read_csv(DATA/"test.csv", index_col=ID)
    disagreements = pred[pred.teacher.ne(pred.logistic)]
    assert len(disagreements)==3
    for i in list(disagreements.index)+list(pred.groupby("teacher").head(1).index):
        answers = {f:int(raw.at[i,f]) for f in fields if pd.notna(raw.at[i,f])}
        result = explain_assessment(answers, FROZEN, LINEAR)
        assert result["profile"] == result["evidence"]["profile"] == pred.at[i,"teacher"]
        assert (result["evidence"]["shap"] is None) == (i in disagreements.index)
