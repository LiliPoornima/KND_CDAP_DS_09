"""User-facing Component 1 credit-risk assessment form."""

from pathlib import Path
from typing import Any
from io import BytesIO
import re
import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.src.credit_risk.home_credit.prediction import (
    BEHAVIOUR_INPUTS,
    FEATURE_DATA_TYPES,
    HIGHER_RISK_CUTOFF,
    SERIOUS_BURDEN,
    UNSTABLE_AT_MOST,
    cr_add_record_flags,
    cr_compute_home_credit_counterfactuals,
    cr_loan_suggestion,
    cr_predict_home_credit_application,
    cr_prepare_home_credit_application,
    cr_reason_stability,
    cr_risk_level,
    cr_source_features,
    cr_stability_label,
    SUGGESTIONS,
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
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "credit_risk"

APPLICATION_AMOUNT_COLUMNS = (
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
)
APPLICATION_AMOUNT_LABELS = {
    "AMT_INCOME_TOTAL": "Income",
    "AMT_CREDIT": "Requested loan amount",
    "AMT_ANNUITY": "Installment",
    "AMT_GOODS_PRICE": "Purchase price / goods value",
}
# In the training data these applicants have no employment length recorded.
NOT_EMPLOYED_TYPES = ("Pensioner", "Unemployed")


@st.cache_resource(show_spinner="Preparing the assessment models. This takes about a minute the first time…")
def _load_form_models(
    prepared_dir: str,
    signature: tuple[int, int, int],
) -> dict[str, dict[str, Any]]:
    """Fit the application-only model and the model with past behaviour."""
    del signature
    from backend.src.credit_risk.home_credit.prediction import (
        cr_fit_home_credit_form_model,
    )

    return {
        "without": cr_fit_home_credit_form_model(prepared_dir, include_behaviour=False, refits=0),
        "with": cr_fit_home_credit_form_model(prepared_dir, include_behaviour=True),
    }


def _show_missing(path: Path) -> None:
    st.error("The assessment model data is not available.")
    st.info(f"Expected prepared data at `{path.relative_to(PROJECT_ROOT)}`.")


def _out_of_training_range(raw: pd.DataFrame, bundle: dict[str, Any]) -> list[str]:
    """Flag monetary inputs that fall outside typical benchmark ranges."""
    warnings = []
    for column in APPLICATION_AMOUNT_COLUMNS:
        value = float(raw.loc[0, column])
        if pd.isna(value):
            continue
        observed = bundle["training_amount_ranges"][column]
        if value < observed["lower_supported"]:
            warnings.append(
                f"{APPLICATION_AMOUNT_LABELS[column]} ({value:,.0f}) is below the usual range in the training data "
                f"({observed['lower_supported']:,.0f})."
            )
        elif value > observed["upper_supported"]:
            warnings.append(
                f"{APPLICATION_AMOUNT_LABELS[column]} ({value:,.0f}) is above the usual range in the training data "
                f"({observed['upper_supported']:,.0f})."
            )
    return warnings


def _validate_application(raw: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return blocking validation errors and non-blocking affordability warnings."""
    row = raw.iloc[0]
    errors = []
    warnings = []
    if row["AMT_INCOME_TOTAL"] <= 0:
        errors.append("Income must be greater than zero.")
    if row["AMT_ANNUITY"] > row["AMT_INCOME_TOTAL"]:
        warnings.append(
            "The installment is higher than the income entered. Check that both "
            "amounts cover the same period."
        )
    if row["CNT_FAM_MEMBERS"] < row["CNT_CHILDREN"] + 1:
        errors.append("Household size must be at least the number of children plus one.")
    return errors, warnings


def _employment_text(years: float) -> str:
    """Describe employment length, which is blank for pensioners and the unemployed."""
    return "not employed" if pd.isna(years) else f"{years:.0f} years"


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
PERSONAL_FEATURES = {
    "CNT_CHILDREN",
    "CNT_FAM_MEMBERS",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
}


def _build_summary(
    raw: pd.DataFrame,
    applicant: pd.DataFrame,
    submission: dict[str, Any],
    result: list[tuple[str, str]],
    reasons: pd.DataFrame | None,
    checks: list[str],
    decision: str,
    notes: str,
) -> pd.DataFrame:
    """Collect the assessment, the officer's decision, and the application."""
    row = raw.iloc[0]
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
    rows += [
        ("Officer decision", decision),
        ("Officer notes", notes.strip() or "None"),
        ("Income", f"{row['AMT_INCOME_TOTAL']:,.0f}"),
        ("Requested loan amount", f"{row['AMT_CREDIT']:,.0f}"),
        ("Installment (same period as income)", f"{row['AMT_ANNUITY']:,.0f}"),
        ("Goods value", "Not entered" if pd.isna(row["AMT_GOODS_PRICE"]) else f"{row['AMT_GOODS_PRICE']:,.0f}"),
        ("Loan product type", row["NAME_CONTRACT_TYPE"]),
        ("Employment / income category", row["NAME_INCOME_TYPE"]),
        ("Occupation", row["OCCUPATION_TYPE"] or "Not reported"),
        ("Employment length", _employment_text(applicant.iloc[0]["YEARS_EMPLOYED"])),
        ("Education", row["NAME_EDUCATION_TYPE"]),
        ("Family status", row["NAME_FAMILY_STATUS"]),
        ("Household size / children", f"{row['CNT_FAM_MEMBERS']} / {row['CNT_CHILDREN']}"),
        ("Housing", row["NAME_HOUSING_TYPE"]),
        ("Owns a car / property", " / ".join(
            "Yes" if row[name] == "Y" else "No" for name in ("FLAG_OWN_CAR", "FLAG_OWN_REALTY")
        )),
    ]
    for data_type, fields in BEHAVIOUR_FORM.items():
        if row.get(BEHAVIOUR_INPUTS[data_type]["flag"], 0):
            text = "; ".join(
                f"{label}: {row[column] * 100:.0f}" if kind == "percent"
                else f"{label}: {row[column]:,.1f}" if kind == "days"
                else f"{label}: {row[column]:,.0f}"
                for column, label, kind, _ in fields
            )
        else:
            text = "No record"
        rows.append((DATA_TYPE_NAMES[data_type], text))
    if debts["provided"]:
        rows += [
            ("Existing debt repayments", f"{debts['repayments']:,.0f}"),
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


FEATURE_LABELS = {
    "AMT_INCOME_TOTAL": "Income",
    "AMT_CREDIT": "Requested loan amount",
    "AMT_ANNUITY": "Installment",
    "AMT_GOODS_PRICE": "Purchase price / goods value",
    "CNT_CHILDREN": "Number of children",
    "CNT_FAM_MEMBERS": "Household size",
    "DAYS_EMPLOYED": "Employment duration",
    "YEARS_EMPLOYED": "Years employed",
    "CREDIT_TO_INCOME_RATIO": "Loan amount / income",
    "ANNUITY_TO_INCOME_RATIO": "Installment / income",
    "CREDIT_TO_GOODS_RATIO": "Loan amount / goods value",
    "ANNUITY_TO_CREDIT_RATIO": "Installment / loan amount",
    "NAME_CONTRACT_TYPE": "Loan product type",
    "NAME_INCOME_TYPE": "Employment / income category",
    "NAME_EDUCATION_TYPE": "Education category",
    "NAME_FAMILY_STATUS": "Family status",
    "NAME_HOUSING_TYPE": "Housing category",
    "OCCUPATION_TYPE": "Occupation",
    "FLAG_OWN_CAR": "Car ownership",
    "FLAG_OWN_REALTY": "Property ownership",
}
# Plain words for each past-behaviour input and has-record flag.
BEHAVIOUR_TEXT = {
    "BUREAU_ACTIVE_CREDIT_COUNT": lambda v: f"{v:.0f} active credits at other lenders",
    "BUREAU_OVERDUE_CREDIT_RATE": lambda v: f"{v:.0%} of bureau credits overdue",
    "BUREAU_DEBT_TO_CREDIT_RATIO": lambda v: f"Bureau debt is {v:.0%} of credit",
    "PREVIOUS_APPLICATION_COUNT": lambda v: f"{v:.0f} previous loan applications",
    "PREVIOUS_REFUSAL_RATE": lambda v: f"{v:.0%} of previous applications refused",
    "INSTALLMENT_LATE_RATE": lambda v: f"Paid {v:.0%} of past instalments late",
    "INSTALLMENT_MEAN_LATE_DAYS": lambda v: f"On average {v:.1f} days late on past instalments",
    "POS_CASH_FUTURE_INSTALLMENTS_SUM": lambda v: f"{v:.0f} store or cash loan instalments still to pay",
    "POS_CASH_MEAN_DPD": lambda v: f"On average {v:.1f} days overdue on store or cash loans",
    "CREDIT_CARD_UTILIZATION_RATIO": lambda v: f"Uses {v:.0%} of the credit card limit",
    "CREDIT_CARD_MEAN_DPD": lambda v: f"On average {v:.1f} days overdue on the credit card",
}
RECORD_TEXT = {
    "HAS_BUREAU_RECORD": ("Has a credit bureau record", "No credit bureau record"),
    "HAS_PREVIOUS_APPLICATION": ("Has applied for loans before", "No previous loan applications"),
    "HAS_INSTALMENT_RECORD": ("Has past instalment records", "No past instalment record"),
    "HAS_POS_CASH_RECORD": ("Has store or cash loans", "No store or cash loan record"),
    "HAS_CREDIT_CARD_RECORD": ("Has a credit card record", "No credit card record"),
}
# Form inputs for each data type: label, kind, and default.
BEHAVIOUR_FORM = {
    "credit bureau records": [
        ("BUREAU_ACTIVE_CREDIT_COUNT", "Active credits at other lenders", "count", 1),
        ("BUREAU_OVERDUE_CREDIT_RATE", "Share of credits overdue (%)", "percent", 0.0),
        ("BUREAU_DEBT_TO_CREDIT_RATIO", "Debt compared with credit (%)", "percent", 25.0),
    ],
    "previous applications": [
        ("PREVIOUS_APPLICATION_COUNT", "Number of previous applications", "count", 2),
        ("PREVIOUS_REFUSAL_RATE", "Share refused (%)", "percent", 0.0),
    ],
    "instalment payments": [
        ("INSTALLMENT_LATE_RATE", "Share of instalments paid late (%)", "percent", 5.0),
        ("INSTALLMENT_MEAN_LATE_DAYS", "Average days late", "days", 0.5),
    ],
    "point-of-sale and cash loans": [
        ("POS_CASH_FUTURE_INSTALLMENTS_SUM", "Instalments still to pay", "count", 10),
        ("POS_CASH_MEAN_DPD", "Average days overdue", "days", 0.0),
    ],
    "credit card use": [
        ("CREDIT_CARD_UTILIZATION_RATIO", "Share of limit used (%)", "percent", 30.0),
        ("CREDIT_CARD_MEAN_DPD", "Average days overdue", "days", 0.0),
    ],
}
DATA_TYPE_NAMES = {
    "application details": "Application details",
    "credit bureau records": "Credit bureau records",
    "previous applications": "Previous loan applications",
    "instalment payments": "Instalment payments",
    "point-of-sale and cash loans": "Store and cash loans",
    "credit card use": "Credit card use",
}


def _reason_text(feature: str, raw: pd.DataFrame, applicant: pd.DataFrame) -> str:
    """Describe one model input, with this applicant's value, in plain words."""
    row, value = raw.iloc[0], applicant.iloc[0][feature]
    if feature in RECORD_TEXT:
        return RECORD_TEXT[feature][0 if value else 1]
    if feature in BEHAVIOUR_TEXT:
        return BEHAVIOUR_TEXT[feature](float(value))
    if feature == "CREDIT_TO_INCOME_RATIO":
        return f"Loan is {value:.1f} times income"
    if feature == "ANNUITY_TO_INCOME_RATIO":
        return f"Installment is {value:.0%} of income"
    if feature == "ANNUITY_TO_CREDIT_RATIO":
        return f"Installment is {value:.1%} of the loan"
    if feature == "YEARS_EMPLOYED":
        return f"Employment: {_employment_text(value)}"
    if feature == "CREDIT_TO_GOODS_RATIO":
        return (
            "Goods value not entered"
            if pd.isna(value)
            else f"Loan is {value:.0%} of the goods value"
        )
    if feature == "FLAG_OWN_CAR":
        return "Owns a car" if value == "Y" else "Does not own a car"
    if feature == "FLAG_OWN_REALTY":
        return "Owns property" if value == "Y" else "Does not own property"
    if feature == "OCCUPATION_TYPE" and row["OCCUPATION_TYPE"] is None:
        return "Occupation not reported"
    if isinstance(value, (int, float, np.number)):
        return f"{FEATURE_LABELS[feature]}: {value:,.0f}"
    return f"{FEATURE_LABELS[feature]}: {value}"


def _build_reasons(
    contributions: pd.DataFrame,
    raw: pd.DataFrame,
    applicant: pd.DataFrame,
    stability: dict[str, int],
) -> pd.DataFrame:
    """Turn SHAP contributions into plain reasons, largest first.

    Each reason has its data type and the number of refitted models that also
    put it in their top 10.
    """
    # These pairs describe the same fact, so they are shown once. A data type
    # with no record is one reason: "no record", not its zero inputs.
    same = {
        "DAYS_EMPLOYED": "YEARS_EMPLOYED",
        "AMT_GOODS_PRICE": "CREDIT_TO_GOODS_RATIO",
    }
    for spec in BEHAVIOUR_INPUTS.values():
        if spec["flag"] in applicant and not applicant.iloc[0][spec["flag"]]:
            same.update(dict.fromkeys(spec["inputs"], spec["flag"]))
    table = (
        contributions.assign(Feature=contributions["Feature"].replace(same))
        .groupby("Feature", as_index=False)["Contribution"]
        .sum()
    )
    counts = pd.Series(stability, dtype=float).rename(index=same).groupby(level=0).max()
    table["Points"] = table["Contribution"] * 100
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
    applicant: pd.DataFrame,
    raw: pd.DataFrame,
    level: str,
    debts: dict[str, Any],
    entered: bool,
) -> list[str]:
    """List what the officer should confirm for this application."""
    row = applicant.iloc[0]
    income = float(raw.loc[0, "AMT_INCOME_TOTAL"])
    checks = []
    if level == "Higher":
        checks.append(
            "Do not decline on this estimate alone. Most applicants at this level had no "
            "payment difficulty in testing."
        )
    if not entered:
        checks.append(
            "Ask for the applicant's credit records. No past behaviour was entered, so the "
            "model treated every type as having no record."
        )
    if debts["provided"]:
        burden = (float(raw.loc[0, "AMT_ANNUITY"]) + debts["repayments"]) / income
        checks.append(
            f"With existing debts, repayments take {burden:.0%} of income. Confirm that the "
            "rest covers living costs. The model does not see these debts."
        )
        if debts["missed_payments"] > 0 or debts["credit_history"] == "Adverse history":
            checks.append(
                "Ask about the missed payments or adverse credit record. The model does not "
                "see them, so the real risk may be higher than shown."
            )
    if row["CREDIT_TO_INCOME_RATIO"] >= 7.5:
        checks.append(
            f"The loan is {row['CREDIT_TO_INCOME_RATIO']:.1f} times income, more than for 9 in "
            "10 applicants in the data. Confirm the purpose and the repayment period."
        )
    checks.append(
        "See proof of pension or other income."
        if raw.loc[0, "NAME_INCOME_TYPE"] in NOT_EMPLOYED_TYPES
        else "See proof of income and employment."
    )
    if raw.loc[0, "OCCUPATION_TYPE"] is None:
        checks.append("Ask for the applicant's occupation, which was not reported.")
    if "Y" in (raw.loc[0, "FLAG_OWN_CAR"], raw.loc[0, "FLAG_OWN_REALTY"]):
        checks.append(
            "If the car or property will be used as security, verify ownership, value, and "
            "existing claims. The model does not check them."
        )
    return checks


def _compute_shap_contributions(
    prepared_dir: Path,
    bundle: dict[str, Any],
    applicant: pd.DataFrame,
) -> pd.DataFrame:
    """Return the SHAP contribution of each model input for one applicant."""
    import shap

    model, features = bundle["model"], bundle["features"]
    records = [spec["record"] for spec in BEHAVIOUR_INPUTS.values()]
    columns = pd.read_csv(prepared_dir / "validation_processed.csv", nrows=0).columns
    usecols = [c for c in dict.fromkeys([*features, *records]) if c in columns]
    # Compare with applicants the model was not trained on. It scores its own
    # training applicants too high, which would make every reason look protective.
    background = cr_add_record_flags(
        pd.read_csv(prepared_dir / "validation_processed.csv", usecols=usecols)
    )[features].sample(n=100, random_state=42)
    preprocessor = model[:-1]
    classifier = model[-1]
    transformed_background = preprocessor.transform(background)
    transformed_applicant = preprocessor.transform(applicant[features])
    if hasattr(transformed_background, "toarray"):
        transformed_background = transformed_background.toarray()
        transformed_applicant = transformed_applicant.toarray()

    def predict_probability(values: np.ndarray) -> np.ndarray:
        raw_probability = classifier.predict_proba(values)[:, 1]
        clipped = np.clip(raw_probability, 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        return bundle["calibrator"].predict_proba(logits)[:, 1]

    explainer = shap.Explainer(
        predict_probability,
        np.asarray(transformed_background, dtype=float),
        algorithm="permutation",
        seed=42,
    )
    shap_values = explainer(
        np.asarray(transformed_applicant, dtype=float),
        max_evals=20 * (2 * transformed_applicant.shape[1] + 1),
    )
    local = pd.DataFrame(
        {"Feature": cr_source_features(model, features), "Contribution": shap_values.values[0]}
    ).groupby("Feature", as_index=False)["Contribution"].sum()
    return local.set_index("Feature").reindex(features, fill_value=0.0).reset_index()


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
            "Personal details such as family status, education, or housing can appear here "
            "because the model uses them. They are not a fair reason to decline."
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
            "Orange raises the estimate and blue lowers it, compared with typical "
            "applicants (SHAP values). This explains the model, not what causes difficulty."
        )


def _apply_counterfactual_target(
    feature_name: str,
    target_value: float,
    current_credit: float,
    current_annuity: float,
) -> None:
    """Copy a suggested value into the matching applicant form fields."""
    if feature_name == "AMT_ANNUITY":
        st.session_state["cr_annuity"] = float(target_value)
    elif feature_name == "AMT_CREDIT":
        st.session_state["cr_credit"] = float(target_value)
        if current_credit > 0:
            st.session_state["cr_annuity"] = round(
                current_annuity * (float(target_value) / current_credit), -2
            )
    elif feature_name == "AMT_INCOME_TOTAL":
        st.session_state["cr_income"] = float(target_value)
    st.session_state["cr_form_updated"] = True


def _format_value(value: Any) -> str:
    return f"{value:,.0f}" if isinstance(value, (int, float)) else str(value)


def _burden_option(
    bundle: dict[str, Any], raw: pd.DataFrame, repayments: float, probability: float
) -> dict[str, Any] | None:
    """Find the instalment that keeps all repayments under 30% of income."""
    income = float(raw.loc[0, "AMT_INCOME_TOTAL"])
    current = float(raw.loc[0, "AMT_ANNUITY"])
    target = np.floor((SERIOUS_BURDEN * income - repayments - 1) / 100) * 100
    if (current + repayments) / income < SERIOUS_BURDEN or target <= 0:
        return None
    changed = raw.copy()
    changed["AMT_ANNUITY"] = target
    return {
        "parameter": "Instalment under 30% of income (longer repayment period)",
        "feature_name": "AMT_ANNUITY",
        "current_value": current,
        "suggested_value": float(target),
        "new_probability": cr_predict_home_credit_application(
            bundle, cr_prepare_home_credit_application(changed, bundle["features"])
        ),
    }


def _render_options(
    bundle: dict[str, Any],
    raw: pd.DataFrame,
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
            args=("AMT_ANNUITY", burden["suggested_value"],
                  float(raw.loc[0, "AMT_CREDIT"]), float(raw.loc[0, "AMT_ANNUITY"])),
            help="Copies this value into the form. Assess the application again to use it.",
        )
    if probability >= threshold:
        if "counterfactuals" not in submission["cache"]:
            with st.spinner("Looking for changes that lower the risk…"):
                submission["cache"]["counterfactuals"] = (
                    cr_compute_home_credit_counterfactuals(bundle, raw)
                )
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
                if option["feature_name"] in {"AMT_ANNUITY", "AMT_CREDIT", "AMT_INCOME_TOTAL"}:
                    button.button(
                        "Use in form",
                        key=f"apply_counterfactual_{option['feature_name']}",
                        use_container_width=True,
                        on_click=_apply_counterfactual_target,
                        args=(
                            option["feature_name"],
                            float(option["suggested_value"]),
                            float(raw.loc[0, "AMT_CREDIT"]),
                            float(raw.loc[0, "AMT_ANNUITY"]),
                        ),
                        help="Copies this value into the form. Assess the application again to use it.",
                    )
            if st.session_state.get("cr_form_updated"):
                st.info(
                    "The form above now has the new value. Select **Assess application** "
                    "again to update the result."
                )
        else:
            st.markdown(
                "No single change that was tried moves the estimate out of the Higher level. "
                "Try a combination below."
            )
    elif burden is None:
        st.markdown("The risk is not Higher, so no change is needed. You can try other amounts below.")
    if probability >= threshold or burden is not None:
        st.caption(
            "A longer repayment period lowers each installment but usually raises total "
            "interest. Income can include a co-borrower if it can be verified. These "
            "changes lower the model's estimate; they do not guarantee repayment."
        )
    with st.expander("Try other amounts", expanded=False):
        _render_interactive_simulator(bundle, raw, probability, threshold, submission)


def _render_interactive_simulator(
    bundle: dict[str, Any],
    raw: pd.DataFrame,
    current_probability: float,
    threshold: float,
    submission: dict[str, Any],
) -> None:
    """Re-score the application with different amounts."""
    current = {
        column: float(raw.loc[0, column])
        for column in ("AMT_CREDIT", "AMT_ANNUITY", "AMT_INCOME_TOTAL")
    }
    run = submission["run"]  # A new assessment starts the simulator again.
    with st.container(border=True):
        columns = st.columns(3)
        simulated = {}
        for box, (column, label, step) in zip(
            columns,
            (
                ("AMT_CREDIT", "Loan amount", 10000.0),
                ("AMT_ANNUITY", "Installment", 1000.0),
                ("AMT_INCOME_TOTAL", "Income (with any co-borrower)", 10000.0),
            ),
        ):
            simulated[column] = box.number_input(
                label,
                min_value=0.0,
                value=current[column],
                step=step,
                key=f"sim_{column}_{run}",
            )
        if simulated["AMT_INCOME_TOTAL"] <= 0:
            st.error("Income must be greater than zero.")
            return
        sim_raw = raw.copy()
        for column, value in simulated.items():
            sim_raw.loc[0, column] = value
        try:
            sim_probability = cr_predict_home_credit_application(
                bundle, cr_prepare_home_credit_application(sim_raw, bundle["features"])
            )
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
        "Research prototype trained on public Home Credit data. It does not approve or "
        "reject loans and has not been validated for Sri Lankan borrowers."
    )


def _render_applicant_assessment() -> None:
    """Render the application form and its result."""
    st.markdown(
        "No credit history is needed: past behaviour is optional. Amounts must be on the "
        "same scale as the Home Credit data; they are not converted to LKR."
    )

    prepared_dir = OUTPUT_ROOT / "home_credit" / "completion_run" / "prepared"
    split_paths = tuple(
        prepared_dir / filename
        for filename in (
            "train_processed.csv",
            "validation_processed.csv",
            "test_processed.csv",
        )
    )
    if not all(path.is_file() for path in split_paths):
        _show_missing(split_paths[0])
        return

    # The amounts live in session state so that a suggested value can be copied
    # into the form. They are missing on a new visit, when old results are cleared.
    if "cr_income" not in st.session_state:
        st.session_state["cr_income"] = 150000.0
        st.session_state["cr_credit"] = 500000.0
        st.session_state["cr_annuity"] = 25000.0
        st.session_state.pop("cr_submission", None)
        st.session_state.pop("cr_form_updated", None)

    with st.form("applicant_credit_assessment"):
        applicant_reference = st.text_input(
            "Applicant reference",
            value="Applicant 001",
            help="Application or borrower identifier for tracking and reporting.",
        )
        st.markdown("**Loan and income**")
        amount_cols = st.columns(2)
        income = amount_cols[0].number_input(
            "Income",
            min_value=0.0,
            step=10000.0,
            help="Most incomes in the training data are between 45,000 and 470,000.",
            key="cr_income",
        )
        requested_credit = amount_cols[1].number_input(
            "Requested loan amount",
            min_value=0.0,
            step=10000.0,
            key="cr_credit",
        )
        amount_cols = st.columns(2)
        annuity = amount_cols[0].number_input(
            "Installment (same period as income)",
            min_value=0.0,
            step=1000.0,
            help="If income is per year, enter one year of installments. The usual share of income is about 16%.",
            key="cr_annuity",
        )
        goods_price = amount_cols[1].number_input(
            "Price of goods being bought (0 if not known)",
            min_value=0.0,
            value=0.0,
            step=10000.0,
            help="If this is 0, the model assumes a typical value.",
        )
        st.markdown("**Applicant details**")
        employment_options = [
            "Working",
            "Commercial associate",
            "Pensioner",
            "State servant",
            "Unemployed",
            "Businessman",
            "Student",
            "Maternity leave",
        ]
        education_options = [
            "Secondary / secondary special",
            "Higher education",
            "Incomplete higher",
            "Lower secondary",
            "Academic degree",
        ]
        family_options = [
            "Married",
            "Single / not married",
            "Civil marriage",
            "Separated",
            "Widow",
            "Unknown",
        ]
        housing_options = [
            "House / apartment",
            "With parents",
            "Municipal apartment",
            "Rented apartment",
            "Office apartment",
            "Co-op apartment",
        ]
        occupation_options = [
            "Unknown / not reported",
            "Laborers",
            "Sales staff",
            "Core staff",
            "Managers",
            "Drivers",
            "High skill tech staff",
            "Accountants",
            "Medicine staff",
            "Security staff",
            "Cooking staff",
            "Cleaning staff",
            "Private service staff",
            "Low-skill Laborers",
            "Waiters/barmen staff",
            "Secretaries",
            "Realty agents",
            "HR staff",
            "IT staff",
        ]
        left, right = st.columns(2)
        contract = left.selectbox("Loan product type", ["Cash loans", "Revolving loans"])
        income_type = right.selectbox("Employment / income category", employment_options)
        education = left.selectbox("Education category", education_options)
        family = right.selectbox("Family status", family_options)
        housing = left.selectbox("Housing category", housing_options)
        occupation = right.selectbox("Occupation", occupation_options)
        car = left.selectbox("Own a car", ["No", "Yes"])
        property_owner = right.selectbox("Own property", ["No", "Yes"])

        detail_cols = st.columns(3)
        children = detail_cols[0].number_input(
            "Number of children", min_value=0, value=0, step=1
        )
        household = detail_cols[1].number_input(
            "Household size", min_value=1, value=2, step=1
        )
        years_employed = detail_cols[2].number_input(
            "Years employed", min_value=0.0, value=5.0, step=1.0,
            help="Not used for pensioners and unemployed applicants.",
        )
        st.markdown("**Past behaviour (optional)**")
        st.caption(
            "Tick each type of record the applicant has and fill it in. A type that is not "
            "ticked counts as **no record**, not as zero."
        )
        behaviour = {}
        for data_type, fields in BEHAVIOUR_FORM.items():
            spec = BEHAVIOUR_INPUTS[data_type]
            with st.container(border=True):
                has = st.checkbox(
                    f"{DATA_TYPE_NAMES[data_type]}: the applicant has a record",
                    key=f"cr_has_{spec['flag']}",
                )
                behaviour[spec["flag"]] = int(has)
                boxes = st.columns(len(fields))
                for box, (column, label, kind, default) in zip(boxes, fields):
                    if kind == "count":
                        value = box.number_input(label, min_value=0, value=default, step=1, key=f"cr_{column}")
                    elif kind == "percent":
                        value = box.number_input(
                            label, min_value=0.0, max_value=100.0, value=default, step=1.0,
                            key=f"cr_{column}",
                        ) / 100
                    else:
                        value = box.number_input(label, min_value=0.0, value=default, step=0.5, key=f"cr_{column}")
                    behaviour[column] = float(value) if has else 0.0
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
                    "Existing debt repayments (same period as income)",
                    min_value=0.0,
                    value=0.0,
                    step=1000.0,
                ),
                "outstanding_balance": debt_cols[1].number_input(
                    "Outstanding loan balances", min_value=0.0, value=0.0, step=10000.0
                ),
                "missed_payments": debt_cols[0].number_input(
                    "Missed payments", min_value=0, value=0, step=1
                ),
                "credit_history": debt_cols[1].selectbox(
                    "Known credit record",
                    ["No known adverse history", "Adverse history", "Unknown / not reported"],
                ),
            }
        submitted = st.form_submit_button(
            "Assess application", type="primary", use_container_width=True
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
            "raw": pd.DataFrame(
                [
                    {
                        "NAME_CONTRACT_TYPE": contract,
                        "FLAG_OWN_CAR": "Y" if car == "Yes" else "N",
                        "FLAG_OWN_REALTY": "Y" if property_owner == "Yes" else "N",
                        "CNT_CHILDREN": children,
                        "AMT_INCOME_TOTAL": income,
                        "AMT_CREDIT": requested_credit,
                        "AMT_ANNUITY": annuity,
                        "AMT_GOODS_PRICE": goods_price if goods_price > 0 else np.nan,
                        "NAME_INCOME_TYPE": income_type,
                        "NAME_EDUCATION_TYPE": education,
                        "NAME_FAMILY_STATUS": family,
                        "NAME_HOUSING_TYPE": housing,
                        "DAYS_EMPLOYED": (
                            np.nan
                            if income_type in NOT_EMPLOYED_TYPES
                            else -years_employed * 365.25
                        ),
                        "OCCUPATION_TYPE": (
                            None if occupation == "Unknown / not reported" else occupation
                        ),
                        "CNT_FAM_MEMBERS": household,
                        **behaviour,
                    }
                ]
            ),
        }
    submission = st.session_state.get("cr_submission")
    if submission is None:
        st.info("Fill in the form and select **Assess application**.")
        return
    _render_assessment_result(submission, prepared_dir, split_paths)


def _render_assessment_result(
    submission: dict[str, Any],
    prepared_dir: Path,
    split_paths: tuple[Path, ...],
) -> None:
    """Score a submitted application and present it to the bank officer."""
    raw = submission["raw"]
    debts = submission["additional_information"]
    cache = submission["cache"]
    signature = tuple(path.stat().st_mtime_ns for path in split_paths)
    validation_errors, validation_warnings = _validate_application(raw)
    if validation_errors:
        st.error("Please correct the following before assessment:")
        for error in validation_errors:
            st.write(f"- {error}")
        return
    try:
        models = _load_form_models(str(prepared_dir), signature)
        bundle, without = models["with"], models["without"]
        notices = validation_warnings + _out_of_training_range(raw, bundle)
        applicant = cr_prepare_home_credit_application(raw, bundle["features"])
        probability = cr_predict_home_credit_application(bundle, applicant)
        probability_without = cr_predict_home_credit_application(
            without, cr_prepare_home_credit_application(raw, without["features"])
        )
    except (ValueError, KeyError, OSError) as exc:
        st.error(f"Could not assess this application: {exc}")
        return

    threshold = float(bundle["threshold"])
    level = cr_risk_level(probability, threshold)
    level_without = cr_risk_level(probability_without, threshold)
    levels = bundle["risk_levels"].set_index("level")
    in_level = round(100 * levels.loc[level, "difficulty_rate"])
    overall = round(
        100 * levels["recorded_difficulty"].sum() / levels["applicants"].sum()
    )
    row = applicant.iloc[0]
    entered = any(raw.loc[0, spec["flag"]] for spec in BEHAVIOUR_INPUTS.values())

    # Reasons come first, because an unstable main reason is a warning.
    reasons, reason_error = None, None
    try:
        # Reuse the result when the page reruns for the same application.
        if "reasons" not in cache:
            with st.spinner("Finding the main reasons…"):
                cache["reasons"] = _build_reasons(
                    _compute_shap_contributions(prepared_dir, bundle, applicant),
                    raw,
                    applicant,
                    cr_reason_stability(bundle, applicant),
                )
        reasons = cache["reasons"]
    except (ImportError, KeyError, OSError, ValueError, RuntimeError) as exc:
        reason_error = exc

    repayments = debts["repayments"] if debts["provided"] else 0.0
    burden = (float(raw.loc[0, "AMT_ANNUITY"]) + repayments) / float(raw.loc[0, "AMT_INCOME_TOTAL"])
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
            "No past behaviour was entered, so the applicant is treated as having no record "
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
    if probability >= 0.30:
        other.append("Estimates above 30% are not reliable for this model.")
    other += notices
    suggestion = cr_loan_suggestion(level, serious, other)
    without_other = [
        "This model does not use past behaviour.",
        *(note for note in other if not note.startswith(("No past", "These main"))),
    ]
    suggestion_without = cr_loan_suggestion(level_without, serious, without_other)
    if "burden_option" not in cache:
        cache["burden_option"] = _burden_option(bundle, raw, repayments, probability)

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
            f"Lower: below {0.7 * threshold:.0%}. Average: {0.7 * threshold:.0%} to "
            f"{threshold:.0%}. Higher: {threshold:.0%} or more. These are research "
            "levels, not your bank's lending policy."
        ),
    )
    tiles[2].metric(
        "Installment / income",
        f"{row['ANNUITY_TO_INCOME_RATIO']:.0%}",
        help="The typical applicant in the data pays 16% of income.",
    )
    tiles[3].metric(
        "Loan / income",
        f"{row['CREDIT_TO_INCOME_RATIO']:.1f}×",
        help="The typical applicant in the data borrows 3.3 times income.",
    )
    evidence = (
        f"{in_level} of every 100 test applicants at this level had payment difficulty, "
        f"against {overall} of every 100 overall"
    )
    st.markdown(f"**What this means:** {evidence}.")
    if probability >= 0.30:
        bins = pd.DataFrame(bundle["test_metrics"]["calibration_bins"])
        high = bins[(bins["bin"] >= 3) & (bins["count"] > 0)]
        difficulty = (high["count"] * high["observed_rate"]).sum()
        st.error(
            f"**Do not rely on this estimate.** Only {int(high['count'].sum())} test "
            f"applicants scored above 30%, and {difficulty:.0f} of them had payment "
            "difficulty. Assess this application by hand."
        )

    st.markdown("**With and without past behaviour**")
    comparison = pd.DataFrame(
        {
            "Model": ["Application details only", "With past behaviour"],
            "Estimated risk": [f"{probability_without:.1%}", f"{probability:.1%}"],
            "Risk level": [level_without, level],
            "Suggestion": [suggestion_without, suggestion],
        }
    )
    st.dataframe(comparison, hide_index=True, width="stretch")
    st.caption(
        "Both models were trained on the same applicants. The second one also uses the past "
        "behaviour entered above; a type that is not ticked counts as no record."
    )

    st.subheader("Why this result?")
    if reason_error is not None:
        st.error(f"The reasons could not be calculated: {reason_error}")
    if reasons is not None:
        _render_reasons(reasons, probability)

    st.subheader("What could change it?")
    _render_options(bundle, raw, probability, threshold, submission)

    st.subheader("Check before you decide")
    checks = _build_checks(applicant, raw, level, debts, entered)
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
    summary = _build_summary(
        raw,
        applicant,
        submission,
        [
            ("Suggestion", suggestion),
            ("Risk level", level),
            ("Estimated risk", f"{probability:.1%}"),
            ("Meaning", evidence),
            (
                "Without past behaviour",
                f"{probability_without:.1%}, {level_without} risk, {suggestion_without}",
            ),
            ("Installment / income", f"{row['ANNUITY_TO_INCOME_RATIO']:.1%}"),
            ("Loan / income", f"{row['CREDIT_TO_INCOME_RATIO']:.2f} times"),
        ]
        + [("Serious warning", text) for text in serious]
        + [("Warning", text) for text in other],
        reasons,
        checks,
        decision,
        notes,
    )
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
