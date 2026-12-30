import json

import pandas as pd
import pytest

from backend.src.financial_inclusion.experiment_04.contract import fields
from backend.src.financial_inclusion.experiment_04.profiles import assess, assign
from backend.src.financial_inclusion.experiment_04.scores import score, top_two, DIMS, A, C, S, U, R
from scripts.financial_inclusion.experiment_04.compare import REPORT, DATA, ID

MODEL = json.loads((REPORT/"model.json").read_text())
FULL = {k: 1 for k in MODEL["indicators"][U]}
FULL.update(con1=1, internet_use=1, con9=1, con12=1, account=1, fin2=1, con18=1,
            con19=1, saved=1, fin24=2, fin24a=3, fin24b=4)


def test_full():
    result = assess(FULL, MODEL)
    assert result["profile"] == "C02-P03" and result["top_gaps"] == []
    assert all(v["points"] == 100 for v in result["dimensions"].values())


def test_structural():
    row = dict(FULL, con18=2, con19=None, saved=0, fin24=7, fin24a=None, fin24b=1,
               pay_utilities=2, receive_transfers=4, domestic_remittances=3)
    result = assess(row, MODEL)
    assert result["applicable"] == 3
    assert result["dimensions"][U]["points"] == pytest.approx(200/3)
    assert result["top_gaps"] == [S, R]
    assert result["dimensions"][S]["gap"] == pytest.approx(56.735)
    assert result["dimensions"][R]["points"] == 0
    assert not result["partial"]
    result = assess(dict(row, pay_utilities=4, receive_wages=4), MODEL)
    assert result["applicable"] == 1 and result["dimensions"][U]["points"] == 100


def test_partial():
    no_phone = dict(FULL, con1=2, con9=None, con12=None, con18=None, con19=None)
    for lock in [None, 2]:
        result = assess(dict(no_phone, con18=lock), MODEL)
        assert result["profile"] is None and set(result["dimensions"]) == {A, U, R}
        assert result["states"]["con19"] != "structural_zero"
    assert assess({}, MODEL)["dimensions"] == {}
    assert A not in assess(dict(FULL, account=0), MODEL)["dimensions"]
    result = assess(dict(FULL, saved=None, receive_wages=5), MODEL,
                    {"saved":"unknown", "receive_wages":"refused"})
    assert result["states"]["saved"] == "unknown" and U not in result["dimensions"]
    with pytest.raises(ValueError):
        assess(FULL, MODEL, {"saved":"unknown"})


def test_ordinals_and_invalid():
    for code, value in [(1,1), (2,.75), (3,.5), (4,.25), (7,0)]:
        row = dict(FULL, con12=code, fin24a=1, fin24b=2)
        d = assess(row, MODEL)["dimensions"]
        assert d[C]["points"] == pytest.approx(100*(2+value)/3)
        assert d[R]["points"] == pytest.approx(100*(1+.25+1/3)/3)
    for code in (5, 8, 9, None):
        assert C not in assess(dict(FULL, con12=code), MODEL)["dimensions"]
    assert top_two(dict.fromkeys(DIMS, .3)) == DIMS[:2]


@pytest.mark.skipif(not (DATA/"development.csv").exists(), reason="Local data required")
def test_replay():
    data = pd.read_csv(DATA/"development.csv").set_index(ID)
    scores, _, _ = score(data)
    # Independent formula check from the survey codes, without the contract maps.
    freq = data.con12.map({1:1, 2:.75, 3:.5, 4:.25, 7:0})
    payments = data[["pay_utilities", "receive_wages", "receive_transfers", "domestic_remittances"]]
    count = 1 + payments.lt([4, 4, 4, 3]).sum(axis=1)
    ease = data.fin24a.map({1:.25, 2:.5, 3:1}).mask(data.fin24.eq(7), 0)
    expected = pd.DataFrame({
        C: (data.internet_use + data.con9.eq(1) + freq)/3,
        A: (data.account + data.fin2.eq(1))/2,
        U: (data.merchantpay_dig + payments.eq(1).sum(axis=1))/count,
        S: (data.con18.eq(1).astype(int) + data.con19.eq(1))/2,
        R: (data.saved + ease + (data.fin24b-1)/3)/3,
    })
    pd.testing.assert_frame_equal(scores, expected)
    saved = pd.read_csv(DATA/"development_gaps.csv", index_col=ID)
    assert saved.index.equals(scores.index)
    assert assign(scores, MODEL) == saved.profile.tolist()
    for i in saved.groupby("profile").head(3).index:
        row = data.loc[i]
        answer = {k:int(row[k]) for k in fields if pd.notna(row[k])}
        result = assess(answer, MODEL)
        assert result["profile"] == saved.at[i, "profile"]
        assert result["top_gaps"] == saved.loc[i, ["first","second"]].dropna().tolist()
        for d in DIMS:
            assert result["dimensions"][d]["gap"] == pytest.approx(100*saved.at[i,d])
