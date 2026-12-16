"""Build the 12-month default label and neutral features for Bondora loans."""

from typing import Any

import numpy as np
import pandas as pd

from backend.src.credit_risk.common.cr_neutral_features import (
    cr_create_neutral_features,
)


TARGET_COLUMN = "default_within_12_months"
FOLLOW_UP_DAYS = 365
COUNTRY_CODES = {"EE": "EST", "FI": "FIN", "ES": "ESP", "SK": "SVK", "NL": "NLD"}
STUDY_COUNTRIES = ["EST", "FIN", "ESP"]
# Incomes before 2011 are in Estonian kroon while loan amounts are in euro, so
# their ratios are wrong. 2014 is also the first full year in all countries.
FIRST_LOAN_YEAR = 2014

GENDER_LABELS = {0: "Male", 1: "Female"}
EDUCATION_LABELS = {
    1: "Primary",
    2: "Basic",
    3: "Vocational",
    4: "Secondary",
    5: "Higher",
}
# Category midpoints in years; trial periods count as just started.
EMPLOYMENT_YEARS = {
    "TrialPeriod": 0.25,
    "UpTo1Year": 0.5,
    "UpTo2Years": 1.5,
    "UpTo3Years": 2.5,
    "UpTo4Years": 3.5,
    "UpTo5Years": 4.5,
    "MoreThan5Years": 7.5,
}
# 1 owner, 7 joint ownership, 8 mortgage, 9 owner with encumbrance.
HOME_OWNER_CODES = {1, 7, 8, 9}
HOME_KNOWN_CODES = set(range(0, 11))


def cr_find_observation_end(data: pd.DataFrame) -> pd.Timestamp:
    """Return the last date on which defaults were still being recorded.

    A file can carry a late report date although default dates stop earlier.
    Using the earlier of the two avoids labelling unobserved loans as good.
    """

    last_default = data["DefaultDate"].max()
    if pd.isna(last_default):
        raise ValueError("No valid DefaultDate values were found.")
    if "ReportAsOfEOD" in data.columns:
        last_report = data["ReportAsOfEOD"].max()
        if pd.notna(last_report):
            return min(last_default, last_report)
    return last_default


def cr_label_bondora_defaults(
    data: pd.DataFrame,
    *,
    follow_up_days: int = FOLLOW_UP_DAYS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep loans with full follow-up and add the 12-month default label."""

    if follow_up_days < 1:
        raise ValueError("follow_up_days must be positive.")
    observation_end = cr_find_observation_end(data)
    window = pd.Timedelta(days=follow_up_days)

    no_date = data["LoanDate"].isna()
    impossible = data["DefaultDate"] < data["LoanDate"]
    too_recent = ~no_date & (data["LoanDate"] + window > observation_end)
    duplicate = data["LoanId"].duplicated()
    keep = ~(no_date | impossible | too_recent | duplicate)

    labelled = data.loc[keep].copy()
    days_to_default = (labelled["DefaultDate"] - labelled["LoanDate"]).dt.days
    labelled[TARGET_COLUMN] = (days_to_default <= follow_up_days).astype(int)
    summary = {
        "rows_in_file": int(len(data)),
        "observation_end": observation_end.date().isoformat(),
        "removed_missing_loan_date": int(no_date.sum()),
        "removed_default_before_loan": int(impossible.sum()),
        "removed_incomplete_follow_up": int(too_recent.sum()),
        "removed_duplicate_loan_id": int(duplicate.sum()),
        "rows_labelled": int(len(labelled)),
    }
    return labelled, summary


def _numeric(data: pd.DataFrame, column: str) -> pd.Series:
    if column not in data.columns:
        return pd.Series(np.nan, index=data.index, dtype=float)
    return pd.to_numeric(data[column], errors="coerce")


def _new_customer(data: pd.DataFrame) -> pd.Series:
    text = data["NewCreditCustomer"].astype("string").str.strip().str.lower()
    return text.map({"true": 1.0, "1": 1.0, "false": 0.0, "0": 0.0}).astype(float)


def cr_standardise_bondora_inputs(data: pd.DataFrame) -> pd.DataFrame:
    """Translate Bondora codes into the shared applicant input schema."""

    home = _numeric(data, "HomeOwnershipType")
    if "EmploymentDurationCurrentEmployer" in data.columns:
        employment = data["EmploymentDurationCurrentEmployer"].map(EMPLOYMENT_YEARS)
    else:
        employment = np.nan
    return pd.DataFrame(
        {
            "monthly_income": _numeric(data, "IncomeTotal"),
            "loan_amount": _numeric(data, "AppliedAmount"),
            "loan_term_months": _numeric(data, "LoanDuration"),
            "monthly_debt_payments": _numeric(data, "LiabilitiesTotal"),
            "existing_liability_count": _numeric(data, "ExistingLiabilities"),
            "employment_years": employment,
            "owns_home": home.isin(HOME_OWNER_CODES)
            .astype(float)
            .where(home.isin(HOME_KNOWN_CODES)),
            "previous_loan_count": _numeric(data, "NoOfPreviousLoansBeforeLoan"),
            "previous_loan_amount": _numeric(data, "AmountOfPreviousLoansBeforeLoan"),
        },
        index=data.index,
    )


def cr_create_bondora_audit_groups(data: pd.DataFrame) -> pd.DataFrame:
    """Return fairness and thin-file groups, kept apart from predictors.

    A thin-file borrower is a new Bondora customer with no earlier Bondora
    loan. Both fields are needed because the platform also calls customers
    with under three months of history "new". Credit elsewhere is unknown.
    """

    gender = _numeric(data, "Gender").map(GENDER_LABELS)
    education = _numeric(data, "Education").map(EDUCATION_LABELS)
    is_new, earlier = _new_customer(data), _numeric(
        data, "NoOfPreviousLoansBeforeLoan"
    )
    thin_file = pd.Series("Has history", index=data.index, dtype="string")
    thin_file = thin_file.mask((is_new == 1) & (earlier == 0), "Thin-file")
    thin_file = thin_file.mask(is_new.isna() | earlier.isna())
    return pd.DataFrame(
        {
            "age": _numeric(data, "Age").where(lambda age: age.between(18, 100)),
            "gender": gender.fillna("[missing]"),
            "education": education.fillna("[missing]"),
            "credit_history": thin_file.fillna("[missing]"),
        },
        index=data.index,
    )


def cr_prepare_bondora_dataset(
    data: pd.DataFrame,
    gni_table: pd.DataFrame,
) -> dict[str, Any]:
    """Return aligned features, target, groups, and split context.

    ``context`` carries country, loan year, and borrower ID so experiments can
    leave a country out and keep one borrower's loans in a single partition.
    """

    labelled, summary = cr_label_bondora_defaults(data)
    country = labelled["Country"].astype("string").str.strip().str.upper()
    country = country.map(COUNTRY_CODES)
    early = labelled["LoanDate"].dt.year < FIRST_LOAN_YEAR
    summary[f"removed_before_{FIRST_LOAN_YEAR}"] = int(early.sum())
    labelled, country = labelled.loc[~early], country.loc[~early]
    in_study = country.isin(STUDY_COUNTRIES)
    labelled, country = labelled.loc[in_study], country.loc[in_study].astype(str)
    summary["removed_other_country"] = int((~in_study).sum())
    summary["rows_final"] = int(len(labelled))
    if labelled.empty:
        raise ValueError("No labelled loans remain for the study countries.")

    years = labelled["LoanDate"].dt.year
    borrower = labelled["LoanId"].astype(str)
    if "PartyId" in labelled.columns:
        borrower = labelled["PartyId"].astype("string").fillna(borrower).astype(str)
    return {
        "features": cr_create_neutral_features(
            cr_standardise_bondora_inputs(labelled),
            gni_table,
            country_codes=country,
            application_years=years,
        ),
        "target": labelled[TARGET_COLUMN],
        "groups": cr_create_bondora_audit_groups(labelled),
        "context": pd.DataFrame(
            {"country": country, "loan_year": years, "borrower_id": borrower}
        ),
        "summary": summary,
    }
