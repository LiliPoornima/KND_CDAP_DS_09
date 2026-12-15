"""Tests for the Bondora loader, label, neutral features, and audit."""

import numpy as np
import pandas as pd
import pytest

from backend.src.credit_risk.bondora.audit import (
    cr_audit_bondora,
    cr_format_bondora_audit,
)
from backend.src.credit_risk.bondora.data_loader import cr_load_bondora_data
from backend.src.credit_risk.bondora.experiment import (
    cr_run_bondora_transfer,
    cr_select_transfer_data,
    cr_split_bondora_by_borrower,
)
from backend.src.credit_risk.bondora.preprocessing import (
    TARGET_COLUMN,
    cr_label_bondora_defaults,
    cr_prepare_bondora_dataset,
)
from backend.src.credit_risk.common.cr_neutral_features import (
    NEUTRAL_FEATURE_COLUMNS,
    cr_create_neutral_features,
    cr_load_gni_per_capita,
)


GNI = pd.DataFrame(
    {
        "country_code": ["EST", "FIN", "ESP"] * 2,
        "year": [2017] * 3 + [2018] * 3,
        "gni_per_capita_lcu": [18_000, 40_000, 25_000, 20_000, 42_000, 26_000],
    }
)


def make_bondora_data(rows: int = 9_000) -> pd.DataFrame:
    """Return synthetic loans across three countries with mixed outcomes."""

    index = np.arange(rows)
    loan_date = pd.Timestamp("2018-01-01") + pd.to_timedelta(index % 300, unit="D")
    defaulted = (index // 12) % 4 == 0
    default_date = pd.Series(loan_date + pd.Timedelta(days=100)).where(defaulted)
    default_date.iloc[-1] = pd.Timestamp("2020-06-01")
    return pd.DataFrame(
        {
            "LoanId": [f"L{i}" for i in index],
            "PartyId": [f"P{i // 2}" for i in index],
            "LoanDate": loan_date,
            "Country": np.array(["EE", "FI", "ES"])[index % 3],
            "AppliedAmount": 2_400.0,
            "LoanDuration": 24,
            "IncomeTotal": 1_000.0,
            "LiabilitiesTotal": 250.0,
            "ExistingLiabilities": 2,
            "EmploymentDurationCurrentEmployer": "UpTo2Years",
            "HomeOwnershipType": np.where(index % 2, 1, 3),
            "NoOfPreviousLoansBeforeLoan": 0,
            "AmountOfPreviousLoansBeforeLoan": 0.0,
            "Age": 20 + index % 40,
            "Gender": (index // 3) % 2,
            "Education": 4,
            "NewCreditCustomer": (index // 6) % 2 == 0,
            "DefaultDate": default_date,
            "ReportAsOfEOD": pd.Timestamp("2021-01-01"),
        }
    )


def test_label_uses_window_and_drops_loans_without_full_follow_up():
    data = pd.DataFrame(
        {
            "LoanId": list("abcdef"),
            "LoanDate": pd.to_datetime(
                ["2018-01-01", "2018-01-01", "2018-01-01", "2019-12-01", "2018-06-01", None]
            ),
            "DefaultDate": pd.to_datetime(
                ["2018-06-01", "2019-06-01", None, None, "2018-05-01", "2020-01-01"]
            ),
            "ReportAsOfEOD": pd.Timestamp("2025-01-01"),
        }
    )
    labelled, summary = cr_label_bondora_defaults(data)

    assert labelled.set_index("LoanId")[TARGET_COLUMN].to_dict() == {
        "a": 1,
        "b": 0,
        "c": 0,
    }
    # Default dates stop in 2020 although the report date is 2025.
    assert summary["observation_end"] == "2020-01-01"
    assert summary["removed_incomplete_follow_up"] == 1
    assert summary["removed_default_before_loan"] == 1


def test_neutral_features_use_prior_year_income_and_hide_country():
    prepared = cr_prepare_bondora_dataset(make_bondora_data(), GNI)
    features, context = prepared["features"], prepared["context"]
    first = features.iloc[0]

    assert context.iloc[0]["country"] == "EST"
    assert first["loan_to_income"] == pytest.approx(0.2)
    assert first["instalment_to_income"] == pytest.approx(0.1)
    assert first["debt_to_income"] == pytest.approx(0.25)
    assert first["income_to_national_average"] == pytest.approx(12_000 / 18_000)
    assert list(features.columns) == NEUTRAL_FEATURE_COLUMNS
    assert not {"country", "age", "gender"} & set(features.columns)


def test_neutral_features_are_unchanged_by_currency():
    applicant = pd.DataFrame(
        {
            "monthly_income": [1_000.0],
            "loan_amount": [2_400.0],
            "loan_term_months": [24],
            "monthly_debt_payments": [250.0],
            "existing_liability_count": [2],
            "employment_years": [1.5],
            "owns_home": [1],
            "previous_loan_count": [1],
            "previous_loan_amount": [600.0],
        }
    )
    money = [
        "monthly_income", "loan_amount", "monthly_debt_payments", "previous_loan_amount"
    ]
    scaled = applicant.copy()
    scaled[money] *= 300
    keys = {
        "country_codes": pd.Series(["EST"]),
        "application_years": pd.Series([2018]),
    }
    scaled_gni = GNI.assign(gni_per_capita_lcu=GNI["gni_per_capita_lcu"] * 300)

    pd.testing.assert_frame_equal(
        cr_create_neutral_features(applicant, GNI, **keys),
        cr_create_neutral_features(scaled, scaled_gni, **keys),
    )


def test_zero_income_and_unknown_country_stay_missing():
    data = make_bondora_data(30)
    data.loc[0, "IncomeTotal"] = 0
    prepared = cr_prepare_bondora_dataset(data, GNI[GNI["country_code"] != "FIN"])
    features = prepared["features"]

    assert np.isnan(features.loc[0, "loan_to_income"])
    assert np.isnan(features.loc[1, "income_to_national_average"])
    assert np.isfinite(features.loc[1, "loan_to_income"])


def test_loader_never_reads_post_loan_or_platform_rating_columns(tmp_path):
    source = make_bondora_data(30).assign(
        Rating="C", Interest=30.0, PrincipalPaymentsMade=10.0, Status="Late"
    )
    path = tmp_path / "LoanData.csv"
    source.to_csv(path, index=False)
    loaded = cr_load_bondora_data(path)

    assert not {"Rating", "Interest", "PrincipalPaymentsMade", "Status"} & set(loaded)
    assert pd.api.types.is_datetime64_any_dtype(loaded["DefaultDate"])

    source.drop(columns="IncomeTotal").to_csv(path, index=False)
    with pytest.raises(ValueError, match="IncomeTotal"):
        cr_load_bondora_data(path)


def test_audit_passes_good_data_and_fails_a_country_without_defaults():
    good = make_bondora_data()
    report = cr_audit_bondora(cr_prepare_bondora_dataset(good, GNI), list(good))
    results = report["checks"]["result"].tolist()
    assert results == ["PASS"] * 6 + ["CHECK"]
    assert "GO (licence" in cr_format_bondora_audit(report)

    bad = good.copy()
    bad.loc[bad["Country"] == "ES", "DefaultDate"] = pd.NaT
    report = cr_audit_bondora(cr_prepare_bondora_dataset(bad, GNI), list(bad))
    assert report["checks"]["result"].iloc[1] == "FAIL"
    assert "NO-GO" in cr_format_bondora_audit(report)


def test_early_loans_in_old_currency_are_removed():
    data = make_bondora_data(60)
    data.loc[0, "LoanDate"] = pd.Timestamp("2010-05-01")
    prepared = cr_prepare_bondora_dataset(data, GNI)

    assert prepared["summary"]["removed_before_2014"] == 1
    assert prepared["context"]["loan_year"].min() >= 2014


def test_thin_file_needs_new_customer_and_no_earlier_loan():
    data = make_bondora_data(60)
    data["NewCreditCustomer"] = True
    data.loc[0, "NoOfPreviousLoansBeforeLoan"] = 1
    data.loc[1, "NewCreditCustomer"] = False
    history = cr_prepare_bondora_dataset(data, GNI)["groups"]["credit_history"]

    assert history.loc[[0, 1, 2]].tolist() == [
        "Has history",
        "Has history",
        "Thin-file",
    ]


def test_gni_loader_reads_world_bank_layout_and_rejects_other_indicators(tmp_path):
    path = tmp_path / "API_NY.GNP.PCAP.CN.csv"
    title = '"Data Source","WDI",\n\n"Last Updated Date","2026-11-11",\n\n'
    header = "Country Name,Country Code,Indicator Name,Indicator Code,2017,2018,\n"
    row = "Estonia,EST,GNI per capita,{code},18000,,\n"
    path.write_text(title + header + row.format(code="NY.GNP.PCAP.CN"))

    table = cr_load_gni_per_capita(path)
    assert table.to_dict("records") == [
        {"country_code": "EST", "year": 2017, "gni_per_capita_lcu": 18000}
    ]

    path.write_text(title + header + row.format(code="NY.GDP.PCAP.CN"))
    with pytest.raises(ValueError, match="NY.GNP.PCAP.CN"):
        cr_load_gni_per_capita(path)


def test_split_keeps_each_borrower_in_one_partition():
    prepared = cr_prepare_bondora_dataset(make_bondora_data(), GNI)
    partition = cr_split_bondora_by_borrower(prepared)
    borrower = prepared["context"]["borrower_id"]

    assert borrower.duplicated().any()
    assert partition.groupby(borrower).nunique().max() == 1
    shares = partition.value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.6, abs=0.02)
    assert shares["validation"] == pytest.approx(0.2, abs=0.02)
    assert shares["test"] == pytest.approx(0.2, abs=0.02)


@pytest.mark.parametrize("country", ["EST", "FIN", "ESP"])
def test_transfer_never_learns_from_the_target_country(country):
    prepared = cr_prepare_bondora_dataset(make_bondora_data(), GNI)
    partition = cr_split_bondora_by_borrower(prepared)
    countries = prepared["context"]["country"]
    local = cr_select_transfer_data(prepared, partition, country, "local")
    transfer = cr_select_transfer_data(prepared, partition, country, "transfer")

    for name in ("train", "validation"):
        assert set(countries.loc[local[name].index]) == {country}
        assert country not in set(countries.loc[transfer[name].index])
    pd.testing.assert_frame_equal(local["test"], transfer["test"])
    assert set(countries.loc[transfer["test"].index]) == {country}
    assert list(transfer["train"]) == [*NEUTRAL_FEATURE_COLUMNS, TARGET_COLUMN]


@pytest.mark.parametrize(("models", "count"), [("baseline", 2), ("improved", 3)])
def test_transfer_run_saves_comparable_results(tmp_path, models, count):
    data = make_bondora_data(1_800)
    data["IncomeTotal"] = 800.0 + np.arange(len(data)) % 700
    prepared = cr_prepare_bondora_dataset(data, GNI)
    output = cr_run_bondora_transfer(prepared, tmp_path, models=models)

    comparison = output["comparison"]
    assert len(comparison) == 3 * 2 * count
    assert (comparison.groupby("Country")["Test loans"].nunique() == 1).all()
    assert (tmp_path / "transfer_comparison.csv").exists()
    assert (tmp_path / "transfer_paired_confidence_intervals.csv").exists()
    assert (tmp_path / "fin_transfer/random_forest_gender_fairness.csv").exists()
    assert not (tmp_path / "esp_transfer/random_forest_gender_fairness.csv").exists()
