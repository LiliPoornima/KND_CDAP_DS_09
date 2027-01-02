"""Streamlit-free Credit Risk helpers used by the FastAPI routes.

Extracted verbatim from the retired Streamlit page
(frontend/components/credit_risk_assessment.py) so the React portal keeps the
same validation, summary and PDF behaviour without depending on Streamlit.
"""

from io import BytesIO
import textwrap
from typing import Any

import pandas as pd

from backend.src.credit_risk.home_credit_2024.prediction import (
    BEHAVIOUR_INPUTS,
    DOWN_PAYMENT,
    EMPLOYED_FROM,
    FAMILY,
    FAMILY_STATES,
    INCOME,
    INCOME_TYPE,
    INCOME_TYPES,
    INSTALMENT,
    LOAN,
    NOT_EMPLOYED,
    OFFER,
    PRICE,
    RATE,
    TERM,
)


AMOUNT_LABELS = {
    INCOME: "Monthly income",
    LOAN: "Requested loan amount",
    INSTALMENT: "Monthly instalment",
    PRICE: "Price of the goods",
}


def _out_of_training_range(raw: dict[str, Any], bundle: dict[str, Any]) -> list[str]:
    """Flag amounts outside the usual range of the training data."""
    warnings = []
    for column, label in AMOUNT_LABELS.items():
        value = raw.get(column)
        if value is None or pd.isna(value):
            continue
        observed = bundle["training_amount_ranges"][column]
        if value < observed["lower_supported"]:
            warnings.append(
                f"{label} ({value:,.0f}) is below the usual range in the training data "
                f"({observed['lower_supported']:,.0f})."
            )
        elif value > observed["upper_supported"]:
            warnings.append(
                f"{label} ({value:,.0f}) is above the usual range in the training data "
                f"({observed['upper_supported']:,.0f})."
            )
    return warnings


def _validate_application(raw: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return blocking validation errors and non-blocking warnings."""
    errors, warnings = [], []
    if raw[INCOME] <= 0:
        errors.append("Monthly income must be greater than zero.")
    if raw[LOAN] <= 0:
        errors.append("The requested loan amount must be greater than zero.")
    if raw[INSTALMENT] > raw[INCOME]:
        warnings.append(
            "The monthly instalment is higher than the monthly income. Check both amounts."
        )
    return errors, warnings


def _employment_text(days: float) -> str:
    """Describe employment length from the employment start, in days before the application."""
    return "not given" if pd.isna(days) else f"{-days / 365.25:.0f} years"


BEHAVIOUR_FORM = {
    "credit bureau records": [
        ("BUREAU_ACTIVE_COUNT", "Active contracts", "count", 2),
        ("BUREAU_LATE_SHARE", "Share of payment months late (%)", "percent", 0.0),
        ("BUREAU_ACTIVE_DEBT", "Debt still owed", "amount", 40000.0),
    ],
    "previous applications": [
        ("PREVIOUS_APPLICATION_COUNT", "Number of previous applications", "count", 2),
        ("PREVIOUS_REJECTED_SHARE", "Share rejected (%)", "percent", 0.0),
    ],
    "instalment payments": [
        ("PAYMENT_numinstpaid_4499208L", "Instalments paid so far", "count", 20),
        ("PAYMENT_pctinstlsallpaidlate1d_3546856L", "Share paid late (%)", "percent", 5.0),
        ("PAYMENT_maxdpdlast24m_143P", "Most days overdue, last 24 months", "count", 0),
    ],
    "tax registry": [
        ("TAX_MEAN_AMOUNT", "Average amount per record", "amount", 1600.0),
        ("TAX_RECORD_COUNT", "Number of records", "count", 5),
        ("TAX_EMPLOYER_COUNT", "Number of employers", "count", 1),
    ],
    "bank accounts": [
        ("ACCOUNT_DEPOSIT_TOTAL_AMOUNT", "Total deposits", "amount", 2000.0),
        ("ACCOUNT_CARD_COUNT", "Number of debit cards", "count", 1),
    ],
}


DATA_TYPE_NAMES = {
    "application details": "Application details",
    "credit bureau records": "Credit bureau records",
    "previous applications": "Previous loan applications",
    "instalment payments": "Instalment payments",
    "tax registry": "Tax registry",
    "bank accounts": "Deposits and debit cards",
}


INCOME_TYPE_NAMES = {code: name for name, code in INCOME_TYPES.items()}


FAMILY_NAMES = {code: name for name, code in FAMILY_STATES.items() if code}


def _amount(value: Any) -> str:
    return "Not entered" if value is None or pd.isna(value) else f"{value:,.0f}"


def _build_summary(
    raw: dict[str, Any],
    submission: dict[str, Any],
    result: list[tuple[str, str]],
    reasons: pd.DataFrame | None,
    checks: list[str],
    decision: str,
    notes: str,
) -> pd.DataFrame:
    """Collect the assessment, the officer's decision, and the application."""
    debts = submission["additional_information"]
    rows = [
        ("Applicant reference", submission["reference"]),
        ("Assessment date", submission["assessed_at"]),
        *result,
    ]
    if reasons is not None:
        for title, part in _split_reasons(reasons):
            rows.append(
                (
                    title,
                    "; ".join(
                        f"{r.Reason} ({r.Points:+.1f} points, {r.Type}, {r.Stability})"
                        for r in part.itertuples()
                    )
                    or "None",
                )
            )
    rows += [(f"Check {number}", text) for number, text in enumerate(checks, start=1)]
    rate = raw.get(RATE)
    rows += [
        ("Officer decision", decision),
        ("Officer notes", notes.strip() or "None"),
        ("Loan type", raw["loan_type"]),
        ("Monthly income", _amount(raw[INCOME])),
        ("Requested loan amount", _amount(raw[LOAN])),
        ("Monthly instalment", _amount(raw[INSTALMENT])),
        ("Number of instalments", f"{raw[TERM]:.0f}"),
        ("Price of the goods", _amount(raw.get(PRICE))),
        ("Down payment", _amount(raw[DOWN_PAYMENT])),
        ("Interest rate", "Not used" if rate is None or pd.isna(rate) else f"{rate:.0%} a year"),
        ("Pre-offered by the lender", "Yes" if raw[OFFER] else "No"),
        ("Income type", INCOME_TYPE_NAMES[raw[INCOME_TYPE]]),
        ("Employment length", _employment_text(raw[EMPLOYED_FROM])),
        ("Family status", FAMILY_NAMES.get(raw[FAMILY], "Not reported")),
    ]
    for data_type, fields in BEHAVIOUR_FORM.items():
        if raw.get(BEHAVIOUR_INPUTS[data_type]["flag"], 0):
            text = "; ".join(
                f"{label}: {raw[column] * 100:.0f}" if kind == "percent"
                else f"{label}: {raw[column]:,.0f}"
                for column, label, kind, _ in fields
            )
        else:
            text = "No record"
        rows.append((DATA_TYPE_NAMES[data_type], text))
    if debts["provided"]:
        rows += [
            ("Other monthly debt repayments", f"{debts['repayments']:,.0f}"),
            ("Outstanding loan balances", f"{debts['outstanding_balance']:,.0f}"),
            ("Missed payments", str(debts["missed_payments"])),
            ("Known credit record", debts["credit_history"]),
        ]
    else:
        rows.append(("Existing debts", "Not entered"))
    return pd.DataFrame(rows, columns=["Item", "Value"]).astype(str)


def _build_pdf(summary: pd.DataFrame) -> bytes | None:
    """Create a PDF of the assessment summary."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except ImportError:
        return None

    output = BytesIO()
    document = canvas.Canvas(output, pagesize=letter)
    _, height = letter
    document.setFont("Helvetica-Bold", 15)
    document.drawString(48, height - 52, "Applicant Credit Risk Assessment")
    document.setFont("Helvetica", 9)
    y = height - 80
    for item, value in summary.itertuples(index=False):
        for line in textwrap.wrap(f"{item}: {value}", width=105, subsequent_indent="    "):
            if y < 60:
                document.showPage()
                document.setFont("Helvetica", 9)
                y = height - 55
            document.drawString(48, y, line)
            y -= 13
        y -= 3
    document.setFont("Helvetica-Oblique", 8)
    document.drawString(
        48,
        35,
        "Research prototype. The model supports, and does not make, the lending decision.",
    )
    document.save()
    return output.getvalue()


def _split_reasons(reasons: pd.DataFrame) -> tuple[tuple[str, pd.DataFrame], ...]:
    """Return up to three main reasons in each direction."""
    visible = reasons[reasons["Points"].abs() >= 0.05]
    return (
        ("Raises the risk", visible[visible["Points"] > 0].head(3)),
        ("Lowers the risk", visible[visible["Points"] < 0].head(3)),
    )


def _build_checks(
    raw: dict[str, Any],
    bundle: dict[str, Any],
    level: str,
    debts: dict[str, Any],
    entered: bool,
) -> list[str]:
    """List what the officer should confirm for this application."""
    income = float(raw[INCOME])
    checks = []
    if level == "Higher":
        checks.append(
            "Do not decline on this estimate alone. Most applicants at this level had no "
            "payment difficulty in testing."
        )
    if not entered:
        checks.append(
            "Ask for the applicant's records. No past records were entered, so the model "
            "treated every type as having no record."
        )
    if debts["provided"]:
        burden = (float(raw[INSTALMENT]) + debts["repayments"]) / income
        checks.append(
            f"With existing debts, repayments take {burden:.0%} of income. Confirm that the "
            "rest covers living costs. The model does not see these debts."
        )
        if debts["missed_payments"] > 0 or debts["credit_history"] == "Adverse history":
            checks.append(
                "Ask about the missed payments or adverse credit record. The model does not "
                "see them, so the real risk may be higher than shown."
            )
    loan_to_income = float(raw[LOAN]) / income
    high = bundle["ratios"]["loan_to_income"][1]
    if loan_to_income >= high:
        checks.append(
            f"The loan is {loan_to_income:.1f} times monthly income, more than for 9 in 10 "
            "applicants in the data. Confirm the purpose and the repayment period."
        )
    checks.append(
        "See proof of pension or other income."
        if raw[INCOME_TYPE] in NOT_EMPLOYED
        else "See proof of income and employment."
    )
    return checks
