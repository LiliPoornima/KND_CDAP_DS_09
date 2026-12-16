"""Country-neutral credit features shared by every dataset and the dashboard.

Inputs are expressed relative to the borrower's own income, or to average
income in their country, so a value means the same thing in any currency. The
country name is used only to look up average income and is never returned.
"""

from pathlib import Path

import numpy as np
import pandas as pd


GNI_INDICATOR_CODE = "NY.GNP.PCAP.CN"
NEUTRAL_INPUT_COLUMNS = [
    "monthly_income",
    "loan_amount",
    "loan_term_months",
    "monthly_debt_payments",
    "existing_liability_count",
    "employment_years",
    "owns_home",
    "previous_loan_count",
    "previous_loan_amount",
]
NEUTRAL_FEATURE_COLUMNS = [
    "loan_to_income",
    "instalment_to_income",
    "debt_to_income",
    "income_to_national_average",
    "loan_term_months",
    "existing_liability_count",
    "employment_years",
    "owns_home",
    "previous_loan_count",
    "previous_loans_to_income",
]


def cr_load_gni_per_capita(file_path: str | Path) -> pd.DataFrame:
    """Load the official World Bank CSV as one row per country and year.

    The download has four title lines, then one column per year. Values are
    GNI per capita in current local currency (indicator NY.GNP.PCAP.CN).
    """

    wide = pd.read_csv(file_path, skiprows=4)
    required = {"Country Code", "Indicator Code"}
    if not required.issubset(wide.columns):
        raise ValueError("File is not a World Bank indicator CSV download.")
    if set(wide["Indicator Code"].dropna()) != {GNI_INDICATOR_CODE}:
        raise ValueError(f"World Bank file must hold {GNI_INDICATOR_CODE}.")

    years = [column for column in wide.columns if str(column).isdigit()]
    table = wide.melt(
        id_vars="Country Code",
        value_vars=years,
        var_name="year",
        value_name="gni_per_capita_lcu",
    ).rename(columns={"Country Code": "country_code"})
    table["year"] = table["year"].astype(int)
    table = table[table["gni_per_capita_lcu"] > 0]
    if table.duplicated(["country_code", "year"]).any():
        raise ValueError("GNI table has repeated country-year rows.")
    return table.sort_values(["country_code", "year"]).reset_index(drop=True)


def cr_create_neutral_features(
    applicants: pd.DataFrame,
    gni_table: pd.DataFrame,
    *,
    country_codes: pd.Series,
    application_years: pd.Series,
) -> pd.DataFrame:
    """Build the shared predictors without fitting anything on the data.

    ``instalment_to_income`` spreads the requested amount evenly over the
    term and leaves out interest, because the interest rate is the lender's
    own risk judgement. National income comes from the year *before* the
    application, as the same-year figure is not yet published. Unknown or
    impossible values stay missing for training-fitted imputation later.
    """

    missing = [c for c in NEUTRAL_INPUT_COLUMNS if c not in applicants.columns]
    if missing:
        raise ValueError(f"Missing neutral feature inputs: {missing}")

    values = applicants[NEUTRAL_INPUT_COLUMNS].astype(float)
    values = values.where(values >= 0)
    income = values["monthly_income"].where(values["monthly_income"] > 0)
    term = values["loan_term_months"].where(values["loan_term_months"] > 0)
    amount = values["loan_amount"].where(values["loan_amount"] > 0)
    yearly_income = income * 12

    lookup = gni_table.set_index(["country_code", "year"])["gni_per_capita_lcu"]
    keys = pd.MultiIndex.from_arrays(
        [
            pd.Series(country_codes).to_numpy(),
            pd.to_numeric(pd.Series(application_years)).to_numpy() - 1,
        ]
    )
    national_income = pd.Series(
        lookup.reindex(keys).to_numpy(), index=applicants.index, dtype=float
    )

    features = pd.DataFrame(index=applicants.index)
    features["loan_to_income"] = amount / yearly_income
    features["instalment_to_income"] = (amount / term) / income
    features["debt_to_income"] = values["monthly_debt_payments"] / income
    features["income_to_national_average"] = yearly_income / national_income
    features["loan_term_months"] = term
    features["existing_liability_count"] = values["existing_liability_count"]
    features["employment_years"] = values["employment_years"]
    features["owns_home"] = values["owns_home"]
    features["previous_loan_count"] = values["previous_loan_count"]
    features["previous_loans_to_income"] = (
        values["previous_loan_amount"] / yearly_income
    )
    return features[NEUTRAL_FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
