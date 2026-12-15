"""Load only the approved Bondora columns from the public loan file.

The public file mixes facts known at application time with facts recorded
after the loan started (payments, recoveries, debt days) and the platform's
own risk assessment (rating, interest rate, expected loss). Only the columns
listed here are ever read, so the others cannot reach a model by accident.
"""

from pathlib import Path

import pandas as pd


# Known when the borrower applies. Only these may be turned into predictors.
APPLICATION_COLUMNS = [
    "AppliedAmount",
    "LoanDuration",
    "IncomeTotal",
    "LiabilitiesTotal",
    "ExistingLiabilities",
    "EmploymentDurationCurrentEmployer",
    "HomeOwnershipType",
    "NoOfPreviousLoansBeforeLoan",
    "AmountOfPreviousLoansBeforeLoan",
]
# Used for splitting, income scaling, or fairness audits; never predictors.
CONTEXT_COLUMNS = ["LoanId", "PartyId", "LoanDate", "Country"]
AUDIT_COLUMNS = ["Age", "Gender", "Education", "NewCreditCustomer"]
# Used only to build the default label.
OUTCOME_COLUMNS = ["DefaultDate", "ReportAsOfEOD"]

APPROVED_COLUMNS = (
    CONTEXT_COLUMNS + APPLICATION_COLUMNS + AUDIT_COLUMNS + OUTCOME_COLUMNS
)
REQUIRED_COLUMNS = [
    "LoanId",
    "LoanDate",
    "Country",
    "AppliedAmount",
    "LoanDuration",
    "IncomeTotal",
    "LiabilitiesTotal",
    "NewCreditCustomer",
    "DefaultDate",
]
DATE_COLUMNS = ["LoanDate", "DefaultDate", "ReportAsOfEOD"]


def cr_list_bondora_columns(file_path: str | Path) -> list[str]:
    """Return the header of a Bondora CSV (or a ZIP holding one CSV)."""

    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Bondora loan file not found: {path}")
    return list(pd.read_csv(path, nrows=0).columns)


def cr_load_bondora_data(file_path: str | Path) -> pd.DataFrame:
    """Read approved columns and parse dates.

    Raises ``ValueError`` when a column needed for the label, the split, or
    the core ratios is absent. Optional approved columns that are absent are
    simply not returned; the audit reports them.
    """

    header = cr_list_bondora_columns(file_path)
    missing = [column for column in REQUIRED_COLUMNS if column not in header]
    if missing:
        raise ValueError(f"Missing required Bondora columns: {missing}")

    selected = [column for column in APPROVED_COLUMNS if column in header]
    data = pd.read_csv(Path(file_path), usecols=selected, low_memory=False)
    if data.empty:
        raise ValueError("Bondora loan file contains no rows.")
    for column in DATE_COLUMNS:
        if column in data.columns:
            data[column] = pd.to_datetime(data[column], errors="coerce")
    return data[selected]
