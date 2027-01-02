"""Tests for the Credit Risk (Home Credit 2024) assessment helpers used by the API."""

import numpy as np
import pandas as pd
import pytest

from backend.src.credit_risk.home_credit.prediction import cr_summarize_risk_levels
from backend.src.credit_risk.home_credit_2024.data_loader import APPLICATION_ONLY
from backend.src.credit_risk.home_credit_2024.prediction import (
    BEHAVIOUR_INPUTS,
    FORM_FEATURES,
    INCOME,
    INSTALMENT,
    LOAN,
    LOAN_TYPES,
    SUGGESTIONS,
    cr24_prepare_application,
    cr_loan_suggestion,
    cr_stability_label,
)
from frontend.api import cr_assessment_helpers as assessment


PAYMENTS = BEHAVIOUR_INPUTS["instalment payments"]
TEXT = ["APP_credtype_322L", "APP_disbursementtype_67L", "APP_inittransactioncode_186L",
        "APP_education_927M", "APP_incometype_1044T", "APP_familystate_447L"]
FAKE_BUNDLE = {
    "features": FORM_FEATURES,
    "categories": {
        "APP_credtype_322L": ["CAL", "COL", "REL"],
        "APP_disbursementtype_67L": ["DD", "GBA", "SBA"],
        "APP_inittransactioncode_186L": ["CASH", "NDF", "POS"],
        "APP_education_927M": ["P97_36_170"],
        "APP_incometype_1044T": ["PRIVATE_SECTOR_EMPLOYEE", "RETIRED_PENSIONER"],
        "APP_familystate_447L": ["MARRIED", "SINGLE"],
    },
    "no_record_values": {
        column: (0.0 if column.endswith("COUNT") else np.nan)
        for spec in BEHAVIOUR_INPUTS.values() for column in spec["inputs"]
    },
    "ratios": {"instalment_to_income": [0.08, 0.26], "loan_to_income": [0.9, 3.4]},
}


def _application(**behaviour):
    return {
        "loan_type": "Cash loan",
        LOAN: 36000.0,
        INSTALMENT: 3000.0,
        "APP_numinstls_657L": 12.0,
        "APP_price_1097A": np.nan,
        "APP_downpmt_116A": 0.0,
        "APP_eir_270L": 0.42,
        "APP_isbidproduct_1095L": 0.0,
        INCOME: 40000.0,
        "APP_mainoccupationinc_384A": 40000.0,
        "APP_incometype_1044T": "PRIVATE_SECTOR_EMPLOYEE",
        "APP_familystate_447L": "MARRIED",
        "APP_empl_employedfrom_271D": -4 * 365.25,
        **behaviour,
    }


def test_a_type_without_a_record_gets_the_no_record_values():
    raw = _application(**{PAYMENTS["flag"]: 0, PAYMENTS["inputs"][0]: 50.0})
    prepared = cr24_prepare_application(raw, FAKE_BUNDLE)
    assert list(prepared.columns) == FORM_FEATURES
    assert prepared.loc[0, PAYMENTS["flag"]] == 0
    assert np.isnan(prepared.loc[0, PAYMENTS["inputs"][0]])

    raw[PAYMENTS["flag"]] = 1
    prepared = cr24_prepare_application(raw, FAKE_BUNDLE)
    assert prepared.loc[0, PAYMENTS["inputs"][0]] == pytest.approx(50.0)


def test_loan_type_sets_its_disbursement_and_transaction_codes():
    for label, (code, disbursement, transaction) in LOAN_TYPES.items():
        prepared = cr24_prepare_application(_application(loan_type=label), FAKE_BUNDLE)
        row = prepared.iloc[0]
        assert (row["APP_credtype_322L"], row["APP_disbursementtype_67L"],
                row["APP_inittransactioncode_186L"]) == (code, disbursement, transaction)
    assert all(isinstance(prepared[c].dtype, pd.CategoricalDtype) for c in TEXT)
    assert pd.isna(prepared.loc[0, "APP_education_927M"])
    application_only = {**FAKE_BUNDLE, "features": APPLICATION_ONLY}
    assert list(cr24_prepare_application(_application(), application_only).columns) == APPLICATION_ONLY


def test_loan_suggestion_covers_every_outcome():
    give, check, decline = SUGGESTIONS
    assert cr_loan_suggestion("Lower", [], []) == give
    assert cr_loan_suggestion("Average", [], ["unusual amount"]) == check
    assert cr_loan_suggestion("Lower", ["missed payments"], []) == check
    assert cr_loan_suggestion("Higher", [], []) == check
    assert cr_loan_suggestion("Higher", ["burden over 30%"], []) == decline


def test_stability_label_boundaries():
    assert cr_stability_label(5).startswith("Stable")
    assert cr_stability_label(4).startswith("Mostly stable")
    assert cr_stability_label(3).startswith("Mostly stable")
    assert cr_stability_label(2).startswith("Check by hand")
    assert cr_stability_label(0).startswith("Check by hand")


def test_checks_warn_about_facts_the_model_does_not_see():
    debts = {
        "provided": True,
        "repayments": 17000.0,
        "missed_payments": 2,
        "credit_history": "No known adverse history",
    }
    checks = " ".join(assessment._build_checks(_application(), FAKE_BUNDLE, "Lower", debts, False))

    assert "50% of income" in checks
    assert "missed payments" in checks
    assert "No past records were entered" in checks


def test_a_large_loan_compared_with_income_is_a_check():
    raw = _application(**{LOAN: 200000.0})
    debts = {"provided": False}
    checks = " ".join(assessment._build_checks(raw, FAKE_BUNDLE, "Average", debts, True))
    assert "5.0 times monthly income" in checks


def test_risk_levels_count_every_applicant():
    table = cr_summarize_risk_levels(
        pd.Series([0, 0, 1, 1]), np.array([0.02, 0.04, 0.05, 0.40]), 0.05
    ).set_index("level")

    assert table["applicants"].to_dict() == {"Lower": 1, "Average": 1, "Higher": 2}
    assert table.loc["Higher", "difficulty_rate"] == 1.0


def test_instalment_is_compared_with_monthly_income():
    raw = _application()
    assert assessment._validate_application(raw) == ([], [])
    raw[INSTALMENT] = 50000.0
    assert len(assessment._validate_application(raw)[1]) == 1
    raw[INCOME] = 0.0
    assert assessment._validate_application(raw)[0]
