"""Tests for the Home Credit 2024 data pipeline, on a tiny fake archive."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from backend.src.credit_risk.home_credit_2024 import data_loader as loader


def _parquet(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


@pytest.fixture
def archive(tmp_path):
    """Three applicants: 0 has a bureau record, 1 and 2 are thin-file."""
    na = None
    tables = {
        "base": pd.DataFrame(
            {"case_id": [0, 1, 2], "date_decision": ["2019-03-01"] * 3,
             "MONTH": [201903] * 3, "WEEK_NUM": [35, 55, 70], "target": [0, 1, 0]}
        ),
        "static_0_0": pd.DataFrame(
            {"case_id": [0, 1, 2], "credamount_770A": [1000.0, 2000.0, 3000.0],
             "credtype_322L": ["CAL", "COL", "CAL"], "isbidproduct_1095L": [True, False, na],
             "lastapplicationdate_877D": ["2019-01-01", "2019-03-05", na],
             "numinstpaid_4499208L": [5.0, 0.0, na], "maxdpdlast24m_143P": [3.0, 0.0, na],
             "datelastunpaid_3546854D": ["2019-02-19", na, na],
             "firstdatedue_489D": ["2019-04-01", na, na]}
        ),
        "static_cb_0": pd.DataFrame(
            {"case_id": [0, 1], "days30_165L": [1.0, 2.0], "pmtaverage_3A": [na, 70.0],
             "pmtaverage_4527227A": [na, 90.0], "dateofbirth_337D": ["1980-03-01", "1990-03-01"]}
        ),
        "person_1": pd.DataFrame(
            {"case_id": [0, 0, 1, 2], "num_group1": [0, 1, 0, 0],
             "birth_259D": ["1979-03-01", na, na, "2000-03-01"],
             "sex_738L": ["F", na, "M", "F"], "childnum_185L": [1.0, na, 0.0, 2.0]}
        ),
        "credit_bureau_a_1_0": pd.DataFrame(
            {"case_id": [0, 0], "outstandingamount_362A": [100.0, na],
             "debtoutstand_525A": [200.0, na], "debtoverdue_47A": [50.0, na],
             "dpdmax_139P": [4.0, na], "dpdmax_757P": [na, 9.0],
             "dateofcredend_289D": ["2020-01-01", na], "dateofcredend_353D": [na, "2018-01-01"],
             "dateofrealrepmt_138D": [na, "2018-02-01"], "dateofcredstart_739D": [na, "2017-01-01"],
             "numberofinstls_320L": [12.0, na], "numberofinstls_229L": [na, 6.0],
             "prolongationcount_599L": [na, na], "prolongationcount_1120L": [na, 1.0]}
        ),
        "credit_bureau_a_2_0": pd.DataFrame(
            {"case_id": [0, 0, 0], "pmts_dpd_1073P": [0.0, 5.0, na],
             "pmts_dpd_303P": [na, na, 0.0], "pmts_overdue_1140A": [0.0, 10.0, na],
             "pmts_overdue_1152A": [na, na, 0.0]}
        ),
        "credit_bureau_b_1": pd.DataFrame({"case_id": [5], "amount_1115A": [1.0]}),
        "credit_bureau_b_2": pd.DataFrame({"case_id": [5]}),
        "applprev_1_0": pd.DataFrame(
            {"case_id": [0, 0, 1], "credamount_590A": [500.0, 700.0, 300.0],
             "creationdate_885D": ["2018-01-01", "2019-06-01", "2018-05-01"],
             "status_219L": ["A", "D", "K"],
             "rejectreason_755M": [loader.MISSING_CODE, "P1", loader.MISSING_CODE],
             "cancelreason_3545846M": [na, na, na], "credacc_credlmt_575A": [0.0, 0.0, 50.0],
             "dtlastpmtallstes_3545839D": [na, na, na]}
        ),
        "tax_registry_a_1": pd.DataFrame(
            {"case_id": [1, 1], "amount_4527230A": [100.0, 999.0],
             "recorddate_4527225D": ["2019-02-01", "2019-04-01"],
             "name_4527232M": ["E1", "E1"]}
        ),
        "tax_registry_b_1": pd.DataFrame(
            {"case_id": [1], "amount_4917619A": [50.0],
             "deductiondate_4917603D": ["2018-01-01"], "name_4917606M": ["E2"]}
        ),
        "tax_registry_c_1": pd.DataFrame(
            {"case_id": [7], "pmtamount_36A": [1.0], "processingdate_168D": ["2019-01-01"],
             "employername_160M": ["E3"]}
        ),
        "deposit_1": pd.DataFrame(
            {"case_id": [2], "amount_416A": [80.0], "openingdate_313D": ["2018-01-01"],
             "contractenddate_991D": [na]}
        ),
        "debitcard_1": pd.DataFrame(
            {"case_id": [2], "last180dayaveragebalance_704A": [10.0],
             "last180dayturnover_1134A": [20.0], "last30dayturnover_651A": [5.0],
             "openingdate_857D": ["2018-06-01"]}
        ),
        "other_1": pd.DataFrame(
            {"case_id": [9], "amtdebitincoming_4809443A": [1.0],
             "amtdebitoutgoing_4809440A": [1.0], "amtdepositbalance_4809441A": [1.0],
             "amtdepositincoming_4809444A": [1.0], "amtdepositoutgoing_4809442A": [1.0]}
        ),
    }
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as z:
        for name, frame in tables.items():
            z.writestr(f"parquet_files/train/train_{name}.parquet", _parquet(frame))
    return loader.Cr24Archive(path)


@pytest.fixture
def built(archive):
    return loader.cr24_build(archive)


def test_thin_file_means_no_bureau_loan_record(built):
    features, groups = built
    assert features["BUREAU_HAS_RECORD"].tolist() == [1.0, 0.0, 0.0]
    assert groups["THIN_FILE"].tolist() == [False, True, True]
    # Bureau queries are a summary, so thin-file applicants can still have them.
    assert features.loc[1, "BUREAU_days30_165L"] == 2.0


def test_counts_are_zero_without_a_record_and_other_values_stay_missing(built):
    features, _ = built
    assert features.loc[1, "BUREAU_CONTRACT_COUNT"] == 0.0
    assert np.isnan(features.loc[1, "BUREAU_ACTIVE_MAX_DPD"])
    assert features.loc[0, "BUREAU_CONTRACT_COUNT"] == 2.0
    assert features.loc[0, "BUREAU_ACTIVE_COUNT"] == 1.0
    assert features.loc[0, "BUREAU_LATE_MONTHS"] == 1.0
    assert features.loc[0, "BUREAU_LATE_SHARE"] == pytest.approx(1 / 3)
    assert features.loc[0, "BUREAU_ACTIVE_OVERDUE_SHARE"] == pytest.approx(0.25)


def test_records_after_the_decision_are_dropped(built):
    features, _ = built
    # Applicant 0's second previous application is dated after the decision.
    assert features.loc[0, "PREVIOUS_APPLICATION_COUNT"] == 1.0
    assert features.loc[0, "PREVIOUS_REJECTED_COUNT"] == 0.0



def test_tax_uses_source_a_only_and_is_not_dropped_by_date(built):
    features, _ = built
    # Registry dates mark when it was checked, so the record dated after the
    # decision is kept. Source B (only in the test weeks) is not used.
    assert features.loc[1, "TAX_RECORD_COUNT"] == 2.0
    assert features.loc[1, "TAX_TOTAL_AMOUNT"] == 1099.0
    assert features.loc[1, "TAX_EMPLOYER_COUNT"] == 1.0
    assert not [c for c in features if c.startswith(("TAX_SOURCE", "TAX_DAYS"))]
    # The first source with a summary value is used.
    assert features.loc[1, "TAX_SUMMARY_MEAN_AMOUNT"] == 70.0


def test_dates_become_days_before_the_decision(built):
    features, groups = built
    assert features.loc[0, "PAYMENT_datelastunpaid_3546854D"] == -10.0
    assert features.loc[0, "PREVIOUS_lastapplicationdate_877D"] == -59.0
    # A past event dated after the decision is unknown; a future due date is kept.
    assert np.isnan(features.loc[1, "PREVIOUS_lastapplicationdate_877D"])
    assert features.loc[0, "APP_firstdatedue_489D"] == 31.0
    assert groups.loc[0, "AGE_YEARS"] == pytest.approx(40, abs=0.01)
    # Without a birth date in the person table, the bureau summary is used.
    assert groups.loc[1, "AGE_YEARS"] == pytest.approx(29, abs=0.01)


def test_every_type_has_a_record_flag(built):
    features, _ = built
    assert features["PREVIOUS_HAS_RECORD"].tolist() == [1.0, 1.0, 0.0]
    # A payment count of 0 is not a record.
    assert features["PAYMENT_HAS_RECORD"].tolist() == [1.0, 0.0, 0.0]
    assert features["TAX_HAS_RECORD"].tolist() == [0.0, 1.0, 0.0]
    assert features["ACCOUNT_HAS_RECORD"].tolist() == [0.0, 0.0, 1.0]
    assert features.loc[2, "ACCOUNT_DEPOSIT_OPEN_COUNT"] == 1.0
    assert features["APP_PERSON_COUNT"].tolist() == [2.0, 1.0, 1.0]
    assert features["APP_isbidproduct_1095L"].tolist()[:2] == [1.0, 0.0]


def test_split_is_by_week(built, tmp_path):
    features, groups = built
    assert loader.cr24_split(groups["WEEK_NUM"]).tolist() == ["train", "validation", "test"]
    assert loader.cr24_split(pd.Series([0, 31, 32])).tolist() == ["unused", "unused", "train"]
    loader.cr24_save(features, groups, tmp_path / "out")
    test = pd.read_parquet(tmp_path / "out" / "test.parquet")
    assert test["case_id"].tolist() == [2]
    assert "CODE_GENDER" not in test and "AGE_YEARS" not in test
    assert loader.cr24_data_type("TAX_TOTAL_AMOUNT") == "tax registry"
    assert loader.cr24_data_type("APP_credamount_770A") == "application details"
