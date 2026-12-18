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
    APPLICATION_FEATURES,
    cr_prepare_home_credit_application,
    cr_predict_home_credit_application,
    cr_compute_home_credit_counterfactuals,
    cr_risk_level,
)
from frontend.components.credit_risk_cross_country import (
    BLUE,
    GRID,
    INK,
    ORANGE,
    _show_chart,
    _style,
    render_cross_country_results,
)
from frontend.components.credit_risk_results import (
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


@st.cache_resource(show_spinner="Preparing the credit-risk assessment model…")
def _load_application_only_model(
    prepared_dir: str,
    signature: tuple[int, int, int],
) -> dict[str, Any]:
    del signature
    from backend.src.credit_risk.home_credit.prediction import (
        cr_fit_home_credit_application_model,
    )

    bundle = cr_fit_home_credit_application_model(prepared_dir)
    if "training_amount_ranges" not in bundle:
        train = pd.read_csv(
            Path(prepared_dir) / "train_processed.csv",
            usecols=list(APPLICATION_AMOUNT_COLUMNS),
        )
        bundle["training_amount_ranges"] = {
            column: {
                "lower_supported": float(train[column].quantile(0.01)),
                "upper_supported": float(train[column].quantile(0.99)),
            }
            for column in APPLICATION_AMOUNT_COLUMNS
        }
    return bundle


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


LEVEL_ADVICE = {
    "Lower": "Continue with your standard checks.",
    "Average": "Continue with your standard checks.",
    "Higher": "Look at this application more closely before deciding.",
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
            rows.append((title, "; ".join(part["Reason"]) or "None"))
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


def _reason_text(feature: str, raw: pd.DataFrame, applicant: pd.DataFrame) -> str:
    """Describe one model input, with this applicant's value, in plain words."""
    row, value = raw.iloc[0], applicant.iloc[0][feature]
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
    contributions: pd.DataFrame, raw: pd.DataFrame, applicant: pd.DataFrame
) -> pd.DataFrame:
    """Turn SHAP contributions into plain reasons, largest first."""
    # These pairs describe the same fact, so they are shown once.
    same = {
        "DAYS_EMPLOYED": "YEARS_EMPLOYED",
        "AMT_GOODS_PRICE": "CREDIT_TO_GOODS_RATIO",
    }
    table = (
        contributions.assign(Feature=contributions["Feature"].replace(same))
        .groupby("Feature", as_index=False)["Contribution"]
        .sum()
    )
    table["Points"] = table["Contribution"] * 100
    table["Reason"] = [
        _reason_text(feature, raw, applicant) for feature in table["Feature"]
    ]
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
    else:
        checks.append(
            "Ask about existing loans, repayments, and missed payments. None were entered, "
            "and the model does not see them."
        )
    if row["ANNUITY_TO_INCOME_RATIO"] >= 0.30:
        checks.append(
            f"The installment takes {row['ANNUITY_TO_INCOME_RATIO']:.0%} of income, more than "
            "for 9 in 10 applicants in the data. Confirm that it is affordable."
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
    """Return the SHAP contribution of each form field for one applicant."""
    import shap

    model = bundle["model"]
    # Compare with applicants the model was not trained on. It scores its own
    # training applicants too high, which would make every reason look protective.
    background = pd.read_csv(
        prepared_dir / "validation_processed.csv",
        usecols=APPLICATION_FEATURES,
    )[APPLICATION_FEATURES].sample(n=100, random_state=42)
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    transformed_background = preprocessor.transform(background)
    transformed_applicant = preprocessor.transform(applicant)
    if hasattr(transformed_background, "toarray"):
        transformed_background = transformed_background.toarray()
        transformed_applicant = transformed_applicant.toarray()
    transformed_names = list(preprocessor.get_feature_names_out())

    def predict_probability(values: np.ndarray) -> np.ndarray:
        raw_probability = classifier.predict_proba(values)[
            :, list(model.classes_).index(1)
        ]
        clipped = np.clip(raw_probability, 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        return bundle["calibrator"].predict_proba(logits)[:, 1]

    explainer = shap.Explainer(
        predict_probability,
        transformed_background,
        algorithm="permutation",
        feature_names=transformed_names,
        seed=42,
    )
    shap_values = explainer(
        transformed_applicant,
        max_evals=20 * (2 * transformed_applicant.shape[1] + 1),
    )
    contributions = dict.fromkeys(APPLICATION_FEATURES, 0.0)
    for transformed_name, contribution in zip(
        transformed_names, shap_values.values[0]
    ):
        candidate = transformed_name.split("__", 1)[-1]
        source_feature = next(
            (
                feature
                for feature in sorted(APPLICATION_FEATURES, key=len, reverse=True)
                if candidate == feature or candidate.startswith(feature + "_")
            ),
            None,
        )
        if source_feature is not None:
            contributions[source_feature] += float(contribution)

    local = pd.DataFrame(
        {
            "Feature": APPLICATION_FEATURES,
            "Factor": [
                FEATURE_LABELS.get(feature, feature)
                for feature in APPLICATION_FEATURES
            ],
            "Contribution": [
                contributions[feature] for feature in APPLICATION_FEATURES
            ],
        }
    )
    return local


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
                st.markdown(f"- {row.Reason} ({row.Points:+.1f} points)")
                shown.append(row.Feature)
    if PERSONAL_FEATURES.intersection(shown):
        st.caption(
            "Personal details such as family status, education, or housing can appear here "
            "because the model uses them. They are not a fair reason to decline."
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


def _render_options(
    bundle: dict[str, Any],
    raw: pd.DataFrame,
    probability: float,
    threshold: float,
    submission: dict[str, Any],
) -> None:
    """Show loan changes to discuss with the applicant, and a what-if tool."""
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
                st.caption(cf["action"])
                if cf.get("feature_name") in {
                    "AMT_ANNUITY",
                    "AMT_CREDIT",
                    "AMT_INCOME_TOTAL",
                }:
                    st.button(
                        "Apply target to applicant form",
                        key=f"apply_counterfactual_{idx}",
                        type="primary",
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
                bundle, cr_prepare_home_credit_application(sim_raw)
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
    assess, reliability, fairness, drivers, countries = st.tabs(
        [
            "Assess an applicant",
            "How reliable is it?",
            "Is it fair?",
            "What drives risk?",
            "Extra check: other countries",
        ]
    )
    with assess:
        _render_applicant_assessment()
    with reliability:
        render_model_results()
    with fairness:
        render_fairness_results()
    with drivers:
        render_explanation_results()
    with countries:
        render_cross_country_results()
    st.divider()
    st.caption(
        "Research prototype trained on public Home Credit data. It does not approve or "
        "reject loans and has not been validated for Sri Lankan borrowers."
    )


def _render_applicant_assessment() -> None:
    """Render the application form and its result."""
    st.markdown(
        "No credit history is needed. Amounts must be on the same scale as the Home Credit "
        "data; they are not converted to LKR."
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
    if "cr_empty_form_initialized" not in st.session_state:
        for key in ("cr_income", "cr_credit", "cr_annuity"):
            st.session_state.pop(key, None)
        st.session_state["cr_empty_form_initialized"] = True

    with st.form("applicant_credit_assessment"):
        applicant_reference = st.text_input(
            "Applicant reference",
            value="",
            help="Application or borrower identifier for tracking and reporting.",
        )
        st.markdown("**Loan and income**")
        amount_cols = st.columns(2)
        income = amount_cols[0].number_input(
            "Income",
            min_value=0.0,
            value=None,
            step=10000.0,
            help="Most incomes in the training data are between 45,000 and 470,000.",
            key="cr_income",
        )
        requested_credit = amount_cols[1].number_input(
            "Requested loan amount",
            min_value=0.0,
            value=None,
            step=10000.0,
            key="cr_credit",
        )
        amount_cols = st.columns(2)
        annuity = amount_cols[0].number_input(
            "Installment (same period as income)",
            min_value=0.0,
            value=None,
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
        contract = left.selectbox("Loan product type", ["Select loan type", "Cash loans", "Revolving loans"])
        income_type = right.selectbox("Employment / income category", ["Select category", *employment_options])
        education = left.selectbox("Education category", ["Select category", *education_options])
        family = right.selectbox("Family status", ["Select status", *family_options])
        housing = left.selectbox("Housing category", ["Select category", *housing_options])
        occupation = right.selectbox("Occupation", ["Select occupation", *occupation_options])
        car = left.selectbox("Own a car", ["Select answer", "No", "Yes"])
        property_owner = right.selectbox("Own property", ["Select answer", "No", "Yes"])

        detail_cols = st.columns(3)
        children = detail_cols[0].number_input(
            "Number of children", min_value=0, value=None, step=1
        )
        household = detail_cols[1].number_input(
            "Household size", min_value=1, value=None, step=1
        )
        years_employed = detail_cols[2].number_input(
            "Years employed", min_value=0.0, value=5.0, step=1.0,
            help="Not used for pensioners and unemployed applicants.",
        )
        with st.expander("Existing debts and repayment record (optional)"):
            st.caption(
                "The model does not use these. They are added to your checks and to the report."
            "Years employed", min_value=0.0, value=None, step=1.0
        )
        st.markdown("**Existing Obligations & Credit Bureau Context (Optional)**")
        additional_information_provided = st.checkbox(
            "Include existing debts, repayments, and bureau history disclosures"
        )
        additional_information = {
            "provided": additional_information_provided,
            "monthly_debt": "Not provided",
            "outstanding_balance": "Not provided",
            "missed_payments": "Not provided",
            "credit_history": "Not provided",
            "credit_utilisation": "Not provided",
        }
        if additional_information_provided:
            additional_cols = st.columns(2)
            additional_information["monthly_debt"] = additional_cols[0].number_input(
                "Existing monthly debt repayments",
                min_value=0.0,
                value=None,
                step=1000.0,
            )
            additional_information["outstanding_balance"] = additional_cols[1].number_input(
                "Outstanding loan balances",
                min_value=0.0,
                value=None,
                step=10000.0,
            )
            additional_cols = st.columns(3)
            additional_information["missed_payments"] = additional_cols[0].number_input(
                "Previous missed payments",
                min_value=0,
                value=None,
                step=1,
            )
            additional_information["credit_history"] = additional_cols[1].selectbox(
                "Previous credit history",
                ["Select history", "No known adverse history", "Adverse history", "Unknown / not reported"],
            )
            additional_information["credit_utilisation"] = additional_cols[2].number_input(
                "Credit utilisation (%)",
                min_value=0.0,
                max_value=100.0,
                value=None,
                step=1.0,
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
    missing_values = []
    required_inputs = {
        "Annual income": income,
        "Requested loan amount": requested_credit,
        "Estimated installment amount": annuity,
        "Number of children": children,
        "Household size": household,
        "Years employed": years_employed,
    }
    missing_values.extend(label for label, value in required_inputs.items() if value is None)
    required_choices = {
        "Loan product type": contract,
        "Employment / income category": income_type,
        "Education category": education,
        "Family status": family,
        "Housing category": housing,
        "Occupation": occupation,
        "Own a car": car,
        "Own property": property_owner,
    }
    missing_values.extend(
        label for label, value in required_choices.items() if value.startswith("Select ")
    )
    if missing_values:
        st.error("Complete the required applicant fields before running the assessment.")
        st.write("Missing: " + ", ".join(missing_values))
        return

    if additional_information_provided and any(
        additional_information[key] is None
        for key in ("monthly_debt", "outstanding_balance", "missed_payments", "credit_utilisation")
    ):
        st.error("Complete the optional debt and credit-history fields, or uncheck that section.")
        return

    signature = tuple(path.stat().st_mtime_ns for path in split_paths)
    validation_errors, validation_warnings = _validate_application(raw)
    if validation_errors:
        st.error("Please correct the following before assessment:")
        for error in validation_errors:
            st.write(f"- {error}")
        return
    try:
        bundle = _load_application_only_model(str(prepared_dir), signature)
        notices = validation_warnings + _out_of_training_range(raw, bundle)
        applicant = cr_prepare_home_credit_application(raw)
        probability = cr_predict_home_credit_application(bundle, applicant)
    except (ValueError, KeyError, OSError) as exc:
        st.error(f"Could not assess this application: {exc}")
        return

    threshold = float(bundle["threshold"])
    level = cr_risk_level(probability, threshold)
    levels = bundle["risk_levels"].set_index("level")
    in_level = round(100 * levels.loc[level, "difficulty_rate"])
    overall = round(
        100 * levels["recorded_difficulty"].sum() / levels["applicants"].sum()
    )
    row = applicant.iloc[0]

    st.subheader(f"Result: {submission['reference']}")
    show = st.warning if level == "Higher" else st.success
    show(f"**{level} risk.** {LEVEL_ADVICE[level]}")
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
    if notices:
        st.warning(
            "**The estimate is less certain:**\n\n"
            + "\n".join(f"- {notice}" for notice in notices)
        )

    st.subheader("Why this result?")
    reasons = None
    try:
        # Reuse the result when the page reruns for the same application.
        if "reasons" not in cache:
            with st.spinner("Finding the main reasons…"):
                cache["reasons"] = _build_reasons(
                    _compute_shap_contributions(prepared_dir, bundle, applicant),
                    raw,
                    applicant,
                )
        reasons = cache["reasons"]
    except (ImportError, KeyError, OSError, ValueError, RuntimeError) as exc:
        st.error(f"The reasons could not be calculated: {exc}")
    if reasons is not None:
        _render_reasons(reasons, probability)

    st.subheader("What could lower the risk?")
    _render_options(bundle, raw, probability, threshold, submission)

    st.subheader("Check before you decide")
    checks = _build_checks(applicant, raw, level, debts)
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
            ("Risk level", level),
            ("Estimated risk", f"{probability:.1%}"),
            ("Meaning", evidence),
            ("Suggested next step", LEVEL_ADVICE[level]),
            ("Installment / income", f"{row['ANNUITY_TO_INCOME_RATIO']:.1%}"),
            ("Loan / income", f"{row['CREDIT_TO_INCOME_RATIO']:.2f} times"),
        ]
        + (
            [("Warning", "Estimates above 30% are not reliable; assess by hand")]
            if probability >= 0.30
            else []
        ),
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
        )
    right.download_button(
        "Download report (CSV)",
        summary.to_csv(index=False).encode("utf-8-sig"),
        f"{file_name}_credit_assessment.csv",
        "text/csv",
        use_container_width=True,
    )
    with st.expander("See the full report"):
        st.dataframe(summary, hide_index=True, use_container_width=True)
