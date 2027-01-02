"""User-facing Component 1 credit-risk assessment form (Home Credit 2024 data)."""

from pathlib import Path
from typing import Any
from io import BytesIO
import re
import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.src.credit_risk.home_credit_2024.prediction import (
    BEHAVIOUR_INPUTS,
    DOWN_PAYMENT,
    EMPLOYED_FROM,
    FAMILY,
    FAMILY_STATES,
    FEATURE_DATA_TYPES,
    INCOME,
    INCOME_TYPE,
    INCOME_TYPES,
    INSTALMENT,
    LOAN,
    LOAN_TYPE,
    LOAN_TYPES,
    NOT_EMPLOYED,
    OCCUPATION_INCOME,
    OFFER,
    PRICE,
    RATE,
    SERIOUS_BURDEN,
    SUGGESTIONS,
    TERM,
    UNSTABLE_AT_MOST,
    cr24_counterfactuals,
    cr24_predict,
    cr24_prepare_application,
    cr24_reason_points,
    cr24_reason_stability,
    cr_loan_suggestion,
    cr_risk_level,
    cr_stability_label,
)
from frontend.components.credit_risk_results import (
    BLUE,
    GRID,
    INK,
    ORANGE,
    _show_chart,
    _style,
    render_data_type_results,
    render_explanation_results,
    render_fairness_results,
    render_model_results,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "credit_risk" / "home_credit_2024" / "processed"
SPLIT_FILES = ("train.parquet", "validation.parquet", "test.parquet")
# The fitted form models are kept next to the (git-ignored) processed data, so
# they are fitted once and not on every visit.
MODEL_FILE = PROCESSED_DIR / "form_models.joblib"

AMOUNT_LABELS = {
    INCOME: "Monthly income",
    LOAN: "Requested loan amount",
    INSTALMENT: "Monthly instalment",
    PRICE: "Price of the goods",
}
# Estimates above this are rare in testing; the page says so.
RELIABLE_UP_TO = 0.20


def _fit_form_models() -> dict[str, dict[str, Any]]:
    from backend.src.credit_risk.home_credit_2024.prediction import cr24_fit_form_model

    return {
        "without": cr24_fit_form_model(PROCESSED_DIR, include_behaviour=False, refits=0),
        "with": cr24_fit_form_model(PROCESSED_DIR, include_behaviour=True),
    }


def form_data_signature() -> tuple[int, ...] | None:
    """Return the change times of the processed splits, or None if one is missing."""
    paths = [PROCESSED_DIR / name for name in SPLIT_FILES]
    if not all(path.is_file() for path in paths):
        return None
    return tuple(path.stat().st_mtime_ns for path in paths)


def read_form_models(signature: tuple[int, ...]) -> dict[str, dict[str, Any]]:
    """Load the two form models, fitting and saving them if the data changed.

    Used by this page and by the web API, so both score with the same models.
    """
    import joblib

    if MODEL_FILE.is_file():
        saved = joblib.load(MODEL_FILE)
        if saved.get("signature") == signature:
            return saved["models"]
    models = _fit_form_models()
    joblib.dump({"signature": signature, "models": models}, MODEL_FILE)
    return models


@st.cache_resource(show_spinner="Preparing the assessment models. The first time takes a few minutes…")
def _load_form_models(signature: tuple[int, ...]) -> dict[str, dict[str, Any]]:
    return read_form_models(signature)


def _show_missing() -> None:
    st.error("The assessment model data is not available.")
    st.info(
        f"Expected the processed Home Credit 2024 data in "
        f"`{PROCESSED_DIR.relative_to(PROJECT_ROOT)}`. Build it with "
        "`python -m backend.src.credit_risk.home_credit_2024.data_loader`."
    )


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


SUGGESTION_GIVE, SUGGESTION_CHECK, SUGGESTION_DECLINE = SUGGESTIONS
SUGGESTION_ADVICE = {
    SUGGESTION_GIVE: "The risk is not high and nothing needs checking first. Continue with "
    "your standard checks. You make the final decision.",
    SUGGESTION_CHECK: "Look at the points below before deciding. You make the final decision.",
    SUGGESTION_DECLINE: "The risk is high and there is a serious warning. A changed loan may "
    "still be possible: see What could change it. You make the final decision.",
}
OFFICER_DECISIONS = (
    "Not decided yet",
    "Approve",
    "Approve with changes",
    "Ask for more information",
    "Refer to a senior officer",
    "Decline",
)
# Personal details the model uses, which should not be a reason to decline.
PERSONAL_FEATURES = {FAMILY, "APP_education_927M"}

# Plain words for each past-record input and has-record flag.
BEHAVIOUR_TEXT = {
    "BUREAU_ACTIVE_COUNT": lambda v: f"{v:.0f} active contracts in the credit bureau",
    "BUREAU_LATE_SHARE": lambda v: f"{v:.0%} of bureau payment months were late",
    "BUREAU_ACTIVE_DEBT": lambda v: f"Owes {v:,.0f} on active bureau contracts",
    "PREVIOUS_APPLICATION_COUNT": lambda v: f"{v:.0f} previous applications to the lender",
    "PREVIOUS_REJECTED_SHARE": lambda v: f"{v:.0%} of previous applications rejected",
    "PAYMENT_numinstpaid_4499208L": lambda v: f"{v:.0f} instalments paid to the lender so far",
    "PAYMENT_pctinstlsallpaidlate1d_3546856L": lambda v: f"{v:.0%} of past instalments paid late",
    "PAYMENT_maxdpdlast24m_143P": lambda v: f"At most {v:.0f} days overdue in the last 24 months",
    "TAX_MEAN_AMOUNT": lambda v: f"Average tax-registry amount {v:,.0f}",
    "TAX_RECORD_COUNT": lambda v: f"{v:.0f} tax-registry records",
    "TAX_EMPLOYER_COUNT": lambda v: f"{v:.0f} employers in the tax registry",
    "ACCOUNT_DEPOSIT_TOTAL_AMOUNT": lambda v: f"Deposits of {v:,.0f}",
    "ACCOUNT_CARD_COUNT": lambda v: f"{v:.0f} debit cards",
}
RECORD_TEXT = {
    "BUREAU_HAS_RECORD": ("Has a credit bureau record", "No credit bureau record"),
    "PREVIOUS_HAS_RECORD": ("Has applied to the lender before", "No previous applications"),
    "PAYMENT_HAS_RECORD": ("Has paid instalments to the lender", "No past instalment record"),
    "TAX_HAS_RECORD": ("Has tax-registry records", "No tax-registry record"),
    "ACCOUNT_HAS_RECORD": ("Has deposits or debit cards", "No deposit or debit card record"),
}
# Form inputs for each data type: column, label, kind, and default.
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
BEHAVIOUR_HELP = {
    "credit bureau records": "Thin-file applicants have no credit bureau record: leave this "
    "unticked for them.",
    "previous applications": "Earlier applications by this applicant to the same lender.",
    "instalment payments": "Instalments the applicant has paid on earlier loans from the lender.",
    "tax registry": "Records of income payments reported to the tax registry, for example "
    "by an employer.",
    "bank accounts": "Deposit accounts and debit cards with the lender.",
}
DATA_TYPE_NAMES = {
    "application details": "Application details",
    "credit bureau records": "Credit bureau records",
    "previous applications": "Previous loan applications",
    "instalment payments": "Instalment payments",
    "tax registry": "Tax registry",
    "bank accounts": "Deposits and debit cards",
}
LOAN_TYPE_NAMES = {code: name for name, (code, _, _) in LOAN_TYPES.items()}
INCOME_TYPE_NAMES = {code: name for name, code in INCOME_TYPES.items()}
FAMILY_NAMES = {code: name for name, code in FAMILY_STATES.items() if code}


def application_raw(
    *,
    loan_type: str,
    requested_credit: float,
    instalment: float,
    term: float,
    goods_price: float,
    down_payment: float,
    rate: float,
    offered: bool,
    income: float,
    income_type: str,
    family: str,
    employment_known: bool,
    years_employed: float,
    behaviour: dict[str, Any],
) -> dict[str, Any]:
    """Turn the form's answers into the model inputs.

    loan_type, income_type and family are the labels shown in the form. rate
    is a fraction a year. Cash loans have no goods price and revolving loans no
    interest rate, so those are missing whatever was entered.
    """
    code = LOAN_TYPES[loan_type][0]
    employed = employment_known and INCOME_TYPES[income_type] not in NOT_EMPLOYED
    return {
        "loan_type": loan_type,
        LOAN: float(requested_credit),
        INSTALMENT: float(instalment),
        TERM: float(term),
        PRICE: np.nan if code == "CAL" else float(goods_price),
        DOWN_PAYMENT: float(down_payment),
        RATE: np.nan if code == "REL" else float(rate),
        OFFER: float(offered),
        # One income answer fills both income fields of the data.
        INCOME: float(income),
        OCCUPATION_INCOME: float(income),
        INCOME_TYPE: INCOME_TYPES[income_type],
        FAMILY: FAMILY_STATES[family],
        EMPLOYED_FROM: -float(years_employed) * 365.25 if employed else np.nan,
        **behaviour,
    }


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


def _reason_text(feature: str, raw: dict[str, Any], applicant: pd.DataFrame) -> str:
    """Describe one model input, with this applicant's value, in plain words."""
    value = applicant.iloc[0][feature]
    if feature in RECORD_TEXT:
        return RECORD_TEXT[feature][0 if value else 1]
    if feature in BEHAVIOUR_TEXT:
        if pd.isna(value):
            label = next(l for f in BEHAVIOUR_FORM.values() for c, l, _, _ in f if c == feature)
            return f"{label.split(' (')[0]}: not known"
        return BEHAVIOUR_TEXT[feature](float(value))
    texts = {
        LOAN: lambda: f"Loan amount {value:,.0f}",
        INSTALMENT: lambda: f"Monthly instalment {value:,.0f}",
        INCOME: lambda: f"Monthly income {value:,.0f}",
        TERM: lambda: f"{value:.0f} instalments",
        DOWN_PAYMENT: lambda: "No down payment" if value == 0 else f"Down payment {value:,.0f}",
        PRICE: lambda: "No goods price (cash loan)" if pd.isna(value) else f"Goods price {value:,.0f}",
        RATE: lambda: "No interest rate given" if pd.isna(value) else f"Interest rate {value:.0%} a year",
        OFFER: lambda: "Pre-offered by the lender" if value else "Not pre-offered by the lender",
        LOAN_TYPE: lambda: raw["loan_type"],
        INCOME_TYPE: lambda: f"Income type: {INCOME_TYPE_NAMES.get(value, value)}",
        EMPLOYED_FROM: lambda: f"Employment length: {_employment_text(value)}",
        FAMILY: lambda: f"Family status: {FAMILY_NAMES.get(value, 'not reported')}",
        "APP_education_927M": lambda: "Education not recorded",
    }
    return texts[feature]() if feature in texts else f"{feature}: {value}"


def _build_reasons(
    points: pd.Series,
    raw: dict[str, Any],
    applicant: pd.DataFrame,
    stability: dict[str, int],
) -> pd.DataFrame:
    """Turn SHAP points into plain reasons, largest first.

    Each reason has its data type and the number of refitted models that also
    put it in their top 10.
    """
    # Fields that come from the same answer are shown once. A data type with no
    # record is one reason: "no record", not its inputs.
    same = {
        OCCUPATION_INCOME: INCOME,
        "APP_disbursementtype_67L": LOAN_TYPE,
        "APP_inittransactioncode_186L": LOAN_TYPE,
    }
    for spec in BEHAVIOUR_INPUTS.values():
        if spec["flag"] in applicant and not applicant.iloc[0][spec["flag"]]:
            same.update(dict.fromkeys(spec["inputs"], spec["flag"]))
    table = (
        points.rename(index=same).groupby(level=0).sum()
        .rename_axis("Feature").reset_index(name="Points")
    )
    counts = pd.Series(stability, dtype=float).rename(index=same).groupby(level=0).max()
    table["Reason"] = [_reason_text(feature, raw, applicant) for feature in table["Feature"]]
    table["Type"] = table["Feature"].map(FEATURE_DATA_TYPES).map(DATA_TYPE_NAMES)
    table["Stable_in"] = counts.reindex(table["Feature"]).fillna(0).astype(int).to_numpy()
    table["Stability"] = table["Stable_in"].map(cr_stability_label)
    return table.reindex(table["Points"].abs().sort_values(ascending=False).index)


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


def _render_reasons(reasons: pd.DataFrame, probability: float) -> None:
    """Show the main reasons in words, with the full chart underneath."""
    change = reasons["Points"].sum()
    st.markdown(
        f"A typical applicant scores about **{probability * 100 - change:.1f}%**. This "
        f"applicant's details change that by **{change:+.1f} points**, to "
        f"**{probability:.1%}**."
    )
    shown = []
    for column, (title, part) in zip(st.columns(2, gap="large"), _split_reasons(reasons)):
        with column, st.container(border=True):
            st.markdown(f"**{'▲' if title.startswith('Raises') else '▼'} {title}**")
            if part.empty:
                st.markdown("Nothing important")
            for row in part.itertuples():
                st.markdown(
                    f"- {row.Reason} ({row.Points:+.1f} points)  \n"
                    f"  <small>{row.Type} · {row.Stability}</small>",
                    unsafe_allow_html=True,
                )
                shown.append(row.Feature)
    if PERSONAL_FEATURES.intersection(shown):
        st.caption(
            "Personal details such as family status or education can appear here because "
            "the model uses them. They are not a fair reason to decline."
        )
    by_type = reasons.groupby("Type")["Points"].sum()
    by_type = by_type[by_type.abs() >= 0.05].sort_values()
    if not by_type.empty:
        st.markdown("**Which data types drove the result?**")
        figure = go.Figure(
            go.Bar(
                x=by_type.to_numpy(),
                y=by_type.index,
                orientation="h",
                marker={
                    "color": [ORANGE if value > 0 else BLUE for value in by_type],
                    "cornerradius": 4,
                },
                text=[f"{value:+.1f}" for value in by_type],
                textposition="outside",
                textfont={"color": INK},
                cliponaxis=False,
                hovertemplate="%{y}: %{x:+.2f} points<extra></extra>",
            )
        )
        figure = _style(figure, height=90 + 34 * len(by_type), y_title="", y_range=None)
        figure.update_layout(margin={"l": 200, "r": 45, "t": 10})
        limit = float(by_type.abs().max()) * 1.3
        figure.update_xaxes(
            title="Total effect on estimated risk (percentage points)",
            range=[-limit, limit], showgrid=True, gridcolor=GRID,
            zeroline=True, zerolinecolor="#94a3b8",
        )
        figure.update_yaxes(showgrid=False, tickfont={"color": INK}, automargin=True)
        _show_chart(figure, "credit_home_reason_types")
    st.caption(
        "Stable means all five models trained on other samples also put this reason in "
        "their top 10. Check by hand means two or fewer did. These cut-offs are our choice."
    )
    with st.expander("See every factor"):
        table = reasons[reasons["Points"].abs() >= 0.05].iloc[::-1]
        figure = go.Figure(
            go.Bar(
                x=table["Points"],
                y=table["Reason"],
                orientation="h",
                marker={
                    "color": [ORANGE if value > 0 else BLUE for value in table["Points"]],
                    "cornerradius": 4,
                },
                text=[f"{value:+.1f}" for value in table["Points"]],
                textposition="outside",
                textfont={"color": INK},
                cliponaxis=False,
                hovertemplate="%{y}: %{x:+.2f} points<extra></extra>",
            )
        )
        figure = _style(figure, height=110 + 30 * len(table), y_title="", y_range=None)
        figure.update_layout(margin={"l": 330, "r": 45, "t": 10})
        limit = float(table["Points"].abs().max() or 1) * 1.25
        figure.update_xaxes(
            title="Effect on estimated risk (percentage points)",
            range=[-limit, limit],
            showgrid=True,
            gridcolor=GRID,
            zeroline=True,
            zerolinecolor="#94a3b8",
        )
        figure.update_yaxes(showgrid=False, tickfont={"color": INK}, automargin=True)
        _show_chart(figure, "credit_home_reasons")
        st.caption(
            "Orange raises the estimate and blue lowers it, compared with a typical "
            "applicant (SHAP values). This explains the model, not what causes difficulty."
        )


FORM_KEYS = {LOAN: "cr_credit", INSTALMENT: "cr_annuity", INCOME: "cr_income"}


def _apply_counterfactual_target(changes: dict[str, float]) -> None:
    """Copy suggested values into the matching form fields."""
    for column, value in changes.items():
        if column in FORM_KEYS:
            st.session_state[FORM_KEYS[column]] = float(value)
    st.session_state["cr_form_updated"] = True


def _format_value(value: Any) -> str:
    return f"{value:,.0f}" if isinstance(value, (int, float)) else str(value)


def _burden_option(
    bundle: dict[str, Any], raw: dict[str, Any], repayments: float
) -> dict[str, Any] | None:
    """Find the instalment that keeps all repayments under 30% of income."""
    income, current = float(raw[INCOME]), float(raw[INSTALMENT])
    target = np.floor((SERIOUS_BURDEN * income - repayments - 1) / 100) * 100
    if (current + repayments) / income < SERIOUS_BURDEN or target <= 0:
        return None
    changed = {**raw, INSTALMENT: float(target)}
    return {
        "parameter": "Instalment under 30% of income (longer repayment period)",
        "feature_name": INSTALMENT,
        "current_value": current,
        "suggested_value": float(target),
        "changes": {INSTALMENT: float(target)},
        "new_probability": cr24_predict(bundle, cr24_prepare_application(changed, bundle)),
    }


def _render_options(
    bundle: dict[str, Any],
    raw: dict[str, Any],
    probability: float,
    threshold: float,
    submission: dict[str, Any],
) -> None:
    """Show loan changes to discuss with the applicant, and a what-if tool."""
    burden = submission["cache"].get("burden_option")
    if burden is not None:
        text, button = st.columns([4, 1], vertical_alignment="center")
        text.markdown(
            f"- **{burden['parameter']}:** {_format_value(burden['current_value'])} → "
            f"**{_format_value(burden['suggested_value'])}** "
            f"(new estimate {burden['new_probability']:.1%}). This removes the serious "
            "warning."
        )
        button.button(
            "Use in form",
            key="apply_burden_option",
            use_container_width=True,
            on_click=_apply_counterfactual_target,
            args=(burden["changes"],),
            help="Copies this value into the form. Assess the application again to use it.",
        )
    if probability >= threshold:
        if "counterfactuals" not in submission["cache"]:
            with st.spinner("Looking for changes that lower the risk…"):
                submission["cache"]["counterfactuals"] = cr24_counterfactuals(bundle, raw)
        options = submission["cache"]["counterfactuals"]
        if options:
            st.markdown("Any one of these changes would move the estimate out of the Higher level:")
            for option in options:
                text, button = st.columns([4, 1], vertical_alignment="center")
                text.markdown(
                    f"- **{option['parameter']}:** {_format_value(option['current_value'])} → "
                    f"**{_format_value(option['suggested_value'])}** "
                    f"(new estimate {option['new_probability']:.1%})"
                )
                button.button(
                    "Use in form",
                    key=f"apply_counterfactual_{option['feature_name']}",
                    use_container_width=True,
                    on_click=_apply_counterfactual_target,
                    args=(option["changes"],),
                    help="Copies this value into the form. Assess the application again to use it.",
                )
        else:
            st.markdown(
                "No single change that was tried moves the estimate out of the Higher level. "
                "Try a combination below."
            )
    elif burden is None:
        st.markdown("The risk is not Higher, so no change is needed. You can try other amounts below.")
    if st.session_state.get("cr_form_updated"):
        st.info(
            "The form above now has the new value. Select **Assess application** again to "
            "update the result."
        )
    if probability >= threshold or burden is not None:
        st.caption(
            "A longer repayment period lowers each instalment but usually raises total "
            "interest. Income can include a co-borrower if it can be verified. These "
            "changes lower the model's estimate; they do not guarantee repayment."
        )
    with st.expander("Try other amounts", expanded=False):
        _render_interactive_simulator(bundle, raw, probability, threshold, submission)


def _render_interactive_simulator(
    bundle: dict[str, Any],
    raw: dict[str, Any],
    current_probability: float,
    threshold: float,
    submission: dict[str, Any],
) -> None:
    """Re-score the application with different amounts."""
    run = submission["run"]  # A new assessment starts the simulator again.
    with st.container(border=True):
        simulated = {}
        for box, (column, label, step) in zip(
            st.columns(3),
            (
                (LOAN, "Loan amount", 1000.0),
                (INSTALMENT, "Monthly instalment", 100.0),
                (INCOME, "Monthly income (with any co-borrower)", 1000.0),
            ),
        ):
            simulated[column] = box.number_input(
                label, min_value=0.0, value=float(raw[column]), step=step,
                key=f"sim_{column}_{run}",
            )
        if simulated[INCOME] <= 0:
            st.error("Income must be greater than zero.")
            return
        changed = {**raw, **simulated, OCCUPATION_INCOME: simulated[INCOME]}
        try:
            sim_probability = cr24_predict(bundle, cr24_prepare_application(changed, bundle))
        except (KeyError, ValueError) as exc:
            st.error(f"These values could not be scored: {exc}")
            return
        change = (sim_probability - current_probability) * 100
        results = st.columns(2)
        results[0].metric(
            "New estimate",
            f"{sim_probability:.1%}",
            delta=f"{change:+.1f} points" if abs(change) >= 0.05 else None,
            delta_color="inverse",
        )
        results[1].metric("Risk level", cr_risk_level(sim_probability, threshold))


def render_credit_risk_assessment() -> None:
    """Render Component 1: the applicant assessment and the saved results."""
    st.title("Credit Risk Assessment")
    st.caption("Component 01 · For bank officers assessing applicants with little or no credit history")
    st.markdown(
        "Enter the application to see **how risky it looks, why, and what to check**. "
        "You make the lending decision."
    )
    assess, helps, reliability, fairness, drivers = st.tabs(
        [
            "Assess an applicant",
            "Which data helps?",
            "How reliable is it?",
            "Is it fair?",
            "Why? (SHAP)",
        ]
    )
    with assess:
        _render_applicant_assessment()
    with helps:
        render_data_type_results()
    with reliability:
        render_model_results()
    with fairness:
        render_fairness_results()
    with drivers:
        render_explanation_results()
    st.divider()
    st.caption(
        "Research prototype trained on public Home Credit data from one consumer lender. "
        "It does not approve or reject loans and has not been validated for borrowers in "
        "any particular country."
    )


def _render_behaviour_inputs() -> dict[str, Any]:
    """Ask for each type of past record. A type that is not ticked has no record."""
    st.markdown("**Past records (optional)**")
    st.caption(
        "Tick each type of record the applicant has and fill it in. A type that is not "
        "ticked counts as **no record**, not as zero."
    )
    behaviour: dict[str, Any] = {}
    for data_type, fields in BEHAVIOUR_FORM.items():
        spec = BEHAVIOUR_INPUTS[data_type]
        with st.container(border=True):
            has = st.checkbox(
                f"{DATA_TYPE_NAMES[data_type]}: the applicant has a record",
                key=f"cr_has_{spec['flag']}",
                help=BEHAVIOUR_HELP[data_type],
            )
            behaviour[spec["flag"]] = int(has)
            if not has:
                continue
            for box, (column, label, kind, default) in zip(st.columns(len(fields)), fields):
                if kind == "count":
                    value = box.number_input(label, min_value=0, value=default, step=1, key=f"cr_{column}")
                elif kind == "percent":
                    value = box.number_input(
                        label, min_value=0.0, max_value=100.0, value=default, step=1.0,
                        key=f"cr_{column}",
                    ) / 100
                else:
                    value = box.number_input(label, min_value=0.0, value=default, step=1000.0, key=f"cr_{column}")
                behaviour[column] = float(value)
    return behaviour


def _render_applicant_assessment() -> None:
    """Render the application form and its result."""
    st.markdown(
        "No credit history is needed: past records are optional. Amounts are monthly and "
        "must be on the same scale as the Home Credit data; they are not converted to any "
        "currency."
    )
    split_paths = tuple(PROCESSED_DIR / name for name in SPLIT_FILES)
    if not all(path.is_file() for path in split_paths):
        _show_missing()
        return

    # The amounts live in session state so that a suggested value can be copied
    # into the form. They are missing on a new visit, when old results are cleared.
    if "cr_income" not in st.session_state:
        st.session_state["cr_income"] = 40000.0
        st.session_state["cr_credit"] = 36000.0
        st.session_state["cr_annuity"] = 3000.0
        st.session_state.pop("cr_submission", None)
        st.session_state.pop("cr_form_updated", None)

    with st.container(border=True):
        applicant_reference = st.text_input(
            "Applicant reference",
            value="Applicant 001",
            help="Application or borrower identifier for tracking and reporting.",
        )
        st.markdown("**Loan**")
        loan_type = st.radio("Loan type", list(LOAN_TYPES), horizontal=True, key="cr_loan_type")
        code = LOAN_TYPES[loan_type][0]
        cols = st.columns(3)
        requested_credit = cols[0].number_input(
            "Requested loan amount", min_value=0.0, step=1000.0, key="cr_credit",
            help="Half of the loans in the training data are between 20,000 and 63,000.",
        )
        annuity = cols[1].number_input(
            "Monthly instalment", min_value=0.0, step=100.0, key="cr_annuity",
            help="The typical instalment in the data is about 7.6% of monthly income.",
        )
        term = cols[2].number_input("Number of instalments", min_value=0, value=12, step=1)
        cols = st.columns(3)
        goods_price = (
            np.nan
            if code == "CAL"
            else cols[0].number_input("Price of the goods", min_value=0.0, value=30000.0, step=1000.0)
        )
        if code == "CAL":
            cols[0].caption("Cash loans have no goods price.")
        down_payment = cols[1].number_input("Down payment", min_value=0.0, value=0.0, step=1000.0)
        rate = (
            np.nan
            if code == "REL"
            else cols[2].number_input(
                "Interest rate (% a year)", min_value=0.0, max_value=100.0,
                value=42.0 if code == "CAL" else 0.0, step=1.0,
                help="Enter 0 for an interest-free store loan.",
            ) / 100
        )
        if code == "REL":
            cols[2].caption("Revolving loans have no fixed interest rate in the data.")
        offered = st.checkbox(
            "The lender offered this loan to the applicant first (pre-offered)",
            help="In the data, about 1 in 10 loans was offered by the lender before the applicant asked.",
        )

        st.markdown("**Applicant**")
        cols = st.columns(3)
        income = cols[0].number_input(
            "Monthly income", min_value=0.0, step=1000.0, key="cr_income",
            help="Half of the incomes in the training data are between 30,000 and 60,000.",
        )
        income_type = cols[1].selectbox("Income type", list(INCOME_TYPES))
        family = cols[2].selectbox("Family status", list(FAMILY_STATES))
        cols = st.columns(3)
        employment_known = cols[0].checkbox(
            "Employment start is known", value=True,
            disabled=INCOME_TYPES[income_type] in NOT_EMPLOYED,
        )
        years_employed = cols[1].number_input(
            "Years with the current employer", min_value=0.0, value=4.0, step=1.0,
            disabled=not employment_known or INCOME_TYPES[income_type] in NOT_EMPLOYED,
        )

    with st.container(border=True):
        behaviour = _render_behaviour_inputs()

    with st.expander("Existing debts and repayment record (optional)"):
        st.caption(
            "The model does not use these. They are added to your checks, your warnings, "
            "and the report."
        )
        provided = st.checkbox("The applicant gave this information")
        debt_cols = st.columns(2)
        debts = {
            "provided": provided,
            "repayments": debt_cols[0].number_input(
                "Other monthly debt repayments", min_value=0.0, value=0.0, step=100.0
            ),
            "outstanding_balance": debt_cols[1].number_input(
                "Outstanding loan balances", min_value=0.0, value=0.0, step=1000.0
            ),
            "missed_payments": debt_cols[0].number_input(
                "Missed payments", min_value=0, value=0, step=1
            ),
            "credit_history": debt_cols[1].selectbox(
                "Known credit record",
                ["No known adverse history", "Adverse history", "Unknown / not reported"],
            ),
        }
    submitted = st.button(
        "Assess application", type="primary", use_container_width=True, key="cr_assess"
    )
    # Keep the label white; a general text colour otherwise hides it.
    st.markdown(
        "<style>.st-key-cr_assess button, .st-key-cr_assess button p "
        "{color: #ffffff !important;}</style>",
        unsafe_allow_html=True,
    )

    if submitted:
        st.session_state.pop("cr_form_updated", None)
        previous = st.session_state.get("cr_submission")
        # Keep the application so its result stays visible when the simulator
        # or another control on the page triggers a rerun.
        st.session_state["cr_submission"] = {
            "run": previous["run"] + 1 if previous else 1,
            "cache": {},
            "reference": applicant_reference,
            "assessed_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
            "additional_information": debts,
            "raw": application_raw(
                loan_type=loan_type,
                requested_credit=requested_credit,
                instalment=annuity,
                term=term,
                goods_price=goods_price,
                down_payment=down_payment,
                rate=rate,
                offered=offered,
                income=income,
                income_type=income_type,
                family=family,
                employment_known=employment_known,
                years_employed=years_employed,
                behaviour=behaviour,
            ),
        }
    submission = st.session_state.get("cr_submission")
    if submission is None:
        st.info("Fill in the form and select **Assess application**.")
        return
    _render_assessment_result(submission, split_paths)


def _high_estimate_note(bundle: dict[str, Any]) -> str:
    probability, target = bundle["test_probability"], bundle["test_target"]
    high = probability >= RELIABLE_UP_TO
    return (
        f"**Do not rely on this estimate.** Only {int(high.sum()):,} of "
        f"{len(probability):,} test applicants scored {RELIABLE_UP_TO:.0%} or more, and "
        f"{int(target[high].sum()):,} of them had payment difficulty. Assess this "
        "application by hand."
    )


def assess_application(
    raw: dict[str, Any],
    debts: dict[str, Any],
    models: dict[str, dict[str, Any]],
    cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score one application and collect everything the officer is shown.

    Used by this page and by the web API, so both give the same result. Run
    _validate_application first. Scoring errors (ValueError, KeyError, OSError)
    are raised; an error while finding the reasons is returned as reason_error.
    ``cache`` keeps the slow parts (reasons, the 30% option) between reruns.
    """
    cache = {} if cache is None else cache
    bundle, without = models["with"], models["without"]
    _, validation_warnings = _validate_application(raw)
    notices = validation_warnings + _out_of_training_range(raw, bundle)
    applicant = cr24_prepare_application(raw, bundle)
    probability = cr24_predict(bundle, applicant)
    probability_without = cr24_predict(without, cr24_prepare_application(raw, without))

    threshold = float(bundle["threshold"])
    level = cr_risk_level(probability, threshold)
    level_without = cr_risk_level(probability_without, threshold)
    levels = bundle["risk_levels"].set_index("level")
    in_level = 100 * levels.loc[level, "difficulty_rate"]
    overall = 100 * levels["recorded_difficulty"].sum() / levels["applicants"].sum()
    entered = any(raw.get(spec["flag"]) for spec in BEHAVIOUR_INPUTS.values())

    # Reasons come first, because an unstable main reason is a warning.
    reasons, reason_error = None, None
    try:
        if "reasons" not in cache:
            points, _ = cr24_reason_points(bundle, applicant)
            cache["reasons"] = _build_reasons(
                points, raw, applicant, cr24_reason_stability(bundle, applicant)
            )
        reasons = cache["reasons"]
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        reason_error = exc

    repayments = debts["repayments"] if debts["provided"] else 0.0
    burden = (float(raw[INSTALMENT]) + repayments) / float(raw[INCOME])
    serious = []
    if burden >= SERIOUS_BURDEN:
        serious.append(
            f"Instalments take {burden:.0%} of income"
            + (", including the existing debts you entered" if repayments else "")
            + ". The limit used here is 30%."
        )
    if debts["provided"] and debts["missed_payments"] > 0:
        serious.append(f"You entered {debts['missed_payments']} missed payments.")
    other = []
    if not entered:
        other.append(
            "No past records were entered, so the applicant is treated as having no record "
            "of any type."
        )
    if reasons is not None:
        raising = _split_reasons(reasons)[0][1]
        unstable = raising[raising["Stable_in"] <= UNSTABLE_AT_MOST]
        if not unstable.empty:
            other.append(
                "These main reasons are not stable when the model is trained again: "
                + "; ".join(unstable["Reason"]) + "."
            )
    if probability >= RELIABLE_UP_TO:
        other.append(f"Estimates of {RELIABLE_UP_TO:.0%} or more are rare and not reliable for this model.")
    other += notices
    suggestion = cr_loan_suggestion(level, serious, other)
    without_other = [
        "This model does not use past records.",
        *(note for note in other if not note.startswith(("No past", "These main"))),
    ]
    suggestion_without = cr_loan_suggestion(level_without, serious, without_other)
    if "burden_option" not in cache:
        cache["burden_option"] = _burden_option(bundle, raw, repayments)
    return {
        "bundle": bundle,
        "applicant": applicant,
        "probability": probability,
        "probability_without": probability_without,
        "threshold": threshold,
        "level": level,
        "level_without": level_without,
        "evidence": (
            f"{in_level:.1f} of every 100 test applicants at this level had payment "
            f"difficulty, against {overall:.1f} of every 100 overall"
        ),
        "entered": entered,
        "reasons": reasons,
        "reason_error": reason_error,
        "serious": serious,
        "other": other,
        "suggestion": suggestion,
        "suggestion_without": suggestion_without,
        "burden_option": cache["burden_option"],
        "instalment_ratio": float(raw[INSTALMENT]) / float(raw[INCOME]),
        "loan_ratio": float(raw[LOAN]) / float(raw[INCOME]),
        "checks": _build_checks(raw, bundle, level, debts, entered),
    }


def result_rows(result: dict[str, Any]) -> list[tuple[str, str]]:
    """The assessment lines at the top of the downloadable report."""
    return (
        [
            ("Suggestion", result["suggestion"]),
            ("Risk level", result["level"]),
            ("Estimated risk", f"{result['probability']:.1%}"),
            ("Meaning", result["evidence"]),
            (
                "Without past records",
                f"{result['probability_without']:.1%}, {result['level_without']} risk, "
                f"{result['suggestion_without']}",
            ),
            ("Instalment / income", f"{result['instalment_ratio']:.1%}"),
            ("Loan / monthly income", f"{result['loan_ratio']:.2f} times"),
        ]
        + [("Serious warning", text) for text in result["serious"]]
        + [("Warning", text) for text in result["other"]]
    )


def _render_assessment_result(submission: dict[str, Any], split_paths: tuple[Path, ...]) -> None:
    """Score a submitted application and present it to the bank officer."""
    raw = submission["raw"]
    debts = submission["additional_information"]
    cache = submission["cache"]
    signature = tuple(path.stat().st_mtime_ns for path in split_paths)
    validation_errors, _ = _validate_application(raw)
    if validation_errors:
        st.error("Please correct the following before assessment:")
        for error in validation_errors:
            st.write(f"- {error}")
        return
    try:
        models = _load_form_models(signature)
        # Reuse the reasons when the page reruns for the same application.
        if "reasons" in cache:
            result = assess_application(raw, debts, models, cache)
        else:
            with st.spinner("Finding the main reasons…"):
                result = assess_application(raw, debts, models, cache)
    except (ValueError, KeyError, OSError) as exc:
        st.error(f"Could not assess this application: {exc}")
        return

    bundle = result["bundle"]
    probability, probability_without = result["probability"], result["probability_without"]
    threshold, level, level_without = result["threshold"], result["level"], result["level_without"]
    reasons, reason_error = result["reasons"], result["reason_error"]
    serious, other = result["serious"], result["other"]
    suggestion, suggestion_without = result["suggestion"], result["suggestion_without"]
    evidence, checks = result["evidence"], result["checks"]

    st.subheader(f"Result: {submission['reference']}")
    banner = {
        SUGGESTION_GIVE: st.success,
        SUGGESTION_CHECK: st.warning,
        SUGGESTION_DECLINE: st.error,
    }[suggestion]
    banner(f"**Suggestion: {suggestion}.** {SUGGESTION_ADVICE[suggestion]}")
    if serious or other:
        lines = [f"- **Serious:** {text}" for text in serious] + [f"- {text}" for text in other]
        st.markdown("**Why this suggestion:**\n" + "\n".join(lines))
    else:
        st.markdown(f"**Why this suggestion:** {level} risk and no warnings.")
    instalment_ratio, loan_ratio = result["instalment_ratio"], result["loan_ratio"]
    typical = bundle["ratios"]
    tiles = st.columns(4)
    tiles[0].metric(
        "Estimated risk",
        f"{probability:.1%}",
        help="Estimated chance of payment difficulty, as recorded in the Home Credit data.",
    )
    tiles[1].metric(
        "Risk level",
        level,
        help=(
            f"Lower: below {0.7 * threshold:.1%}. Average: {0.7 * threshold:.1%} to "
            f"{threshold:.0%}. Higher: {threshold:.0%} or more. These are research "
            "levels, not your bank's lending policy."
        ),
    )
    tiles[2].metric(
        "Instalment / income",
        f"{instalment_ratio:.0%}",
        help=f"The typical applicant in the data pays {typical['instalment_to_income'][0]:.0%} of monthly income.",
    )
    tiles[3].metric(
        "Loan / monthly income",
        f"{loan_ratio:.1f}×",
        help=f"The typical applicant in the data borrows {typical['loan_to_income'][0]:.1f} times monthly income.",
    )
    st.markdown(f"**What this means:** {evidence}.")
    if probability >= RELIABLE_UP_TO:
        st.error(_high_estimate_note(bundle))

    st.markdown("**With and without past records**")
    comparison = pd.DataFrame(
        {
            "Model": ["Application details only", "With past records"],
            "Estimated risk": [f"{probability_without:.1%}", f"{probability:.1%}"],
            "Risk level": [level_without, level],
            "Suggestion": [suggestion_without, suggestion],
        }
    )
    st.dataframe(comparison, hide_index=True, width="stretch")
    st.caption(
        "Both models were trained on the same applicants. The second one also uses the past "
        "records entered above; a type that is not ticked counts as no record."
    )

    st.subheader("Why this result?")
    if reason_error is not None:
        st.error(f"The reasons could not be calculated: {reason_error}")
    if reasons is not None:
        _render_reasons(reasons, probability)

    st.subheader("What could change it?")
    _render_options(bundle, raw, probability, threshold, submission)

    st.subheader("Check before you decide")
    st.markdown("\n".join(f"- {check}" for check in checks))

    st.subheader("Your decision")
    run = submission["run"]
    decision = st.selectbox("Decision", OFFICER_DECISIONS, key=f"cr_decision_{run}")
    notes = st.text_area(
        "Reason for your decision",
        key=f"cr_notes_{run}",
        placeholder="For example: payslips checked, longer repayment period agreed",
    )
    st.caption("This is only added to the report you download. The app does not store it.")
    summary = _build_summary(raw, submission, result_rows(result), reasons, checks, decision, notes)
    file_name = re.sub(r"[^\w-]+", "_", submission["reference"]).strip("_") or "applicant"
    left, right = st.columns(2)
    pdf_summary = _build_pdf(summary)
    if pdf_summary is None:
        left.warning("ReportLab is not installed, so the PDF is not available.")
    else:
        left.download_button(
            "Download report (PDF)",
            pdf_summary,
            f"{file_name}_credit_assessment.pdf",
            "application/pdf",
            use_container_width=True,
            key="cr_download_pdf",
        )
    right.download_button(
        "Download report (CSV)",
        summary.to_csv(index=False).encode("utf-8-sig"),
        f"{file_name}_credit_assessment.csv",
        "text/csv",
        use_container_width=True,
        key="cr_download_csv",
    )
    # Keep the button labels white; a general text colour otherwise hides them.
    st.markdown(
        "<style>[class*='st-key-cr_download_'] button, "
        "[class*='st-key-cr_download_'] button p {color: #ffffff !important;}</style>",
        unsafe_allow_html=True,
    )
    with st.expander("See the full report"):
        st.dataframe(summary, hide_index=True, use_container_width=True)
