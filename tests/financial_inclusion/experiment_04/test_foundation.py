import json

import pandas as pd
import pytest

from scripts.financial_inclusion.experiment_04.foundation import (
    DATA, FORM, GEO, ID, META, fields, split, states,
)


def test_routes():
    samples = pd.DataFrame([
        dict(con1=2),
        dict(con1=1, con18=2, fin24=7, receive_wages=4),
        dict(con1=1, con18=1, fin24=2, fin24a=5, receive_wages=5),
        dict(con1=2, con18=1, fin24=7, fin24a=1),
        dict(con1=1, con18=8, fin24=9, fin2=7),
    ])
    s = states(samples)
    assert s.con19.tolist() == ["structural_skip", "structural_zero", "missing",
                                "parent_unresolved", "parent_unresolved"]
    assert s.fin24a.tolist() == ["parent_unresolved", "structural_zero", "refused",
                                 "route_conflict", "parent_unresolved"]
    assert s.receive_wages[1] == "not_applicable"
    assert s.receive_wages[2] == "unknown_or_refused"
    assert s.con18[4] == "unknown" and s.fin2[4] == "invalid"


def test_contract():
    form = json.loads((FORM/"questions.json").read_text())
    assert form["fields"] == json.loads(json.dumps(fields))
    assert len(fields) == 17 and set(fields).isdisjoint(META)


def test_split_tie():
    frame = pd.DataFrame({ID: range(6), GEO: list("BBBAAA"), "economy": list("BBBAAA")})
    result = split(frame, 3)
    assert result.query("split == 'development'")[GEO].tolist() == ["A", "A", "B"]
    pd.testing.assert_frame_equal(result, split(frame.iloc[::-1], 3))


@pytest.mark.skipif(not (DATA/"eligible_core.csv").exists(), reason="Run foundation first")
def test_export():
    core = pd.read_csv(DATA/"eligible_core.csv")
    manifest = pd.read_csv(DATA/"split_manifest.csv")
    assert len(core) == 58525 and core[GEO].nunique() == 75
    assert core.con1.eq(1).all()
    assert states(core).isin(["valid", "structural_zero", "not_applicable"]).all().all()
    pd.testing.assert_frame_equal(split(core).reset_index(drop=True), manifest)
    for label, rows in manifest.groupby("split"):
        frame = pd.read_csv(DATA/f"{label}.csv")
        pd.testing.assert_frame_equal(frame, core.set_index(ID).loc[rows[ID]].reset_index()
                                      .reindex(columns=core.columns))
