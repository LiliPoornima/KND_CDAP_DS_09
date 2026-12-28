"""Saved Component 1 results shown in the Home page's Credit Risk section.

Every number comes from files written by the experiments:

* ``home_credit/behaviour_ablation``: the main study of five behavioural data
  types, four models, and thin-file borrowers (``cr_behaviour_ablation``).
* ``home_credit/form_models``: the two models behind the applicant form
  (``cr_form_model_results``).
"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


INK, MUTED, GRID, SURFACE = "#172b4d", "#64748b", "#e2e8f0", "#ffffff"
BLUE, ORANGE, TEAL, PURPLE = "#1769aa", "#c2570c", "#0d9488", "#7c3aed"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = PROJECT_ROOT / "outputs" / "credit_risk"
STUDY_RUN = "home_credit/behaviour_ablation"
FORM_RUN = "home_credit/form_models"

MAIN_MODEL = "LightGBM"
MODELS = ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM"]
MODEL_COLORS = dict(zip(MODELS, (TEAL, BLUE, PURPLE, ORANGE)))
FEATURE_SETS = {
    "application only": "Application details only",
    "conventional": "Application details and external scores",
    "full": "Everything, with all past behaviour",
}
DATA_TYPES = {
    "credit bureau records": "Credit bureau records",
    "previous applications": "Previous loan applications",
    "instalment payments": "Instalment payments",
    "point-of-sale and cash loans": "Store and cash loans",
    "credit card use": "Credit card use",
}
BORROWERS = {"thin_file": "Thin-file borrowers", "with_record": "Borrowers with a bureau record"}
BORROWER_TYPE_NAMES = {"thin_file": "thin-file", "with_record": "with bureau record"}
TYPE_COLORS = {"thin-file": ORANGE, "with bureau record": BLUE}
GENDERS = {"F": "Women", "M": "Men"}
FEATURE_NAMES = {
    "MEAN_EXTERNAL_SCORE": "Average external credit score",
    "EXT_SOURCE_1": "External credit score 1",
    "EXT_SOURCE_2": "External credit score 2",
    "EXT_SOURCE_3": "External credit score 3",
    "CREDIT_TO_GOODS_RATIO": "Loan amount relative to goods value",
    "ANNUITY_TO_CREDIT_RATIO": "Instalment relative to loan",
    "ANNUITY_TO_INCOME_RATIO": "Instalment relative to income",
    "AMT_ANNUITY": "Instalment amount",
    "AMT_GOODS_PRICE": "Goods value",
    "AMT_CREDIT": "Loan amount",
    "DAYS_EMPLOYED": "Employment length",
    "YEARS_EMPLOYED": "Years employed",
    "DAYS_BIRTH": "Age",
    "NAME_EDUCATION_TYPE": "Education",
    "NAME_INCOME_TYPE": "Income type",
    "ORGANIZATION_TYPE": "Employer type",
    "OCCUPATION_TYPE": "Occupation",
    "CODE_GENDER": "Gender",
    "DAYS_ID_PUBLISH": "Days since ID document issued",
    "DAYS_LAST_PHONE_CHANGE": "Days since phone changed",
    "DAYS_REGISTRATION": "Days since registration changed",
    "REGION_POPULATION_RELATIVE": "Region population",
    "OWN_CAR_AGE": "Age of car",
    "INSTALLMENT_LATE_RATE": "Share of past instalments paid late",
    "INSTALLMENT_MEAN_LATE_DAYS": "Average days late on past instalments",
    "INSTALLMENT_PAYMENT_AMOUNT_SUM": "Total paid on past instalments",
    "PREVIOUS_CREDIT_TO_APPLICATION_AMOUNT_RATIO": "Past credit relative to amount applied for",
    "PREVIOUS_REFUSAL_RATE": "Share of past applications refused",
    "POS_CASH_FUTURE_INSTALLMENTS_SUM": "Store and cash loan instalments still to pay",
    "BUREAU_MEAN_CREDIT_AGE_DAYS": "Average age of bureau credits",
    "BUREAU_DEBT_TO_CREDIT_RATIO": "Bureau debt relative to credit",
    "BUREAU_ACTIVE_CREDIT_COUNT": "Active bureau credits",
    "CREDIT_CARD_UTILIZATION_RATIO": "Share of credit card limit used",
}
PREFIX_TYPES = {
    "BUREAU_": "credit bureau records",
    "PREVIOUS_": "previous applications",
    "INSTALLMENT_": "instalment payments",
    "POS_CASH_": "point-of-sale and cash loans",
    "CREDIT_CARD_": "credit card use",
}


@st.cache_data(show_spinner=False)
def _load_table(path_string: str, modified_ns: int) -> pd.DataFrame:
    del modified_ns  # Part of the cache key, so new results are picked up.
    return pd.read_csv(path_string)


def _style(figure: go.Figure, *, height: int, y_title: str, y_range: list | None) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 65, "r": 25, "t": 45, "b": 55},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"color": INK, "size": 13},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        bargap=0.45,
        bargroupgap=0.08,
    )
    figure.update_xaxes(showgrid=False, linecolor=GRID, tickfont={"color": INK})
    figure.update_yaxes(
        title=y_title, range=y_range, gridcolor=GRID, zeroline=False, tickfont={"color": MUTED}
    )
    return figure


def _show_chart(figure: go.Figure, key: str) -> None:
    st.plotly_chart(figure, theme=None, key=key, config={"displayModeBar": False})


def _load(relative: str) -> pd.DataFrame | None:
    """Load one saved table, or say which file is missing."""
    path = RESULTS_ROOT / relative
    if not path.is_file():
        st.info(f"This result has not been generated yet: `{relative}`")
        return None
    return _load_table(str(path), path.stat().st_mtime_ns)


def _feature_name(feature: str) -> str:
    return FEATURE_NAMES.get(feature, feature.replace("_", " ").capitalize())


def _feature_type(feature: str) -> str:
    for prefix, data_type in PREFIX_TYPES.items():
        if feature.startswith(prefix):
            return DATA_TYPES[data_type]
    return "Application and other details"


def _borrower_choice(key: str) -> str:
    """Let the user switch between thin-file borrowers and the others."""
    return st.radio(
        "Show results for",
        list(BORROWERS),
        format_func=BORROWERS.get,
        horizontal=True,
        key=key,
    )


def _changes(design: str) -> pd.DataFrame | None:
    """LightGBM changes for each data type, in one design: add or remove."""
    table = _load(f"{STUDY_RUN}/paired_differences.csv")
    if table is None:
        return None
    prefix = "conventional + " if design == "add" else "without "
    return table[
        (table["model"] == MAIN_MODEL) & table["scenario"].str.startswith(prefix)
    ]


def _stability_means() -> pd.DataFrame | None:
    table = _load(f"{STUDY_RUN}/explanation_stability.csv")
    if table is None:
        return None
    return table.groupby(["scenario", "borrower_type"])["top_10_overlap"].agg(["mean", "min", "max"])


# ---------------------------------------------------------------- Which data helps?


def render_data_type_results() -> None:
    """The novelty: five data types against four checks, for each borrower type."""
    st.markdown(
        "This is the main research result. Each type of past-behaviour data was **added on "
        "its own** to application details and external scores, and the model was trained "
        "again. The table shows what changed for each of the four checks."
    )
    left, right = st.columns([3, 2])
    with left:
        borrower = _borrower_choice("credit_types_borrower")
    with right:
        design = st.radio(
            "Test",
            ["add", "remove"],
            format_func={"add": "Add one type", "remove": "Remove one type"}.get,
            horizontal=True,
            key="credit_types_design",
            help="Remove one type takes it out of the model that has everything.",
        )
    changes = _changes(design)
    stability = _stability_means()
    if changes is None or stability is None:
        return

    def change(measure: str) -> pd.Series:
        return changes[changes["measure"] == measure].set_index("data_type")

    auc, ece = change(f"roc_auc_{borrower}"), change(f"ece_{borrower}")
    fpr, gap = change(f"fpr_{borrower}"), change("thin_file_fpr_gap")
    name = BORROWER_TYPE_NAMES[borrower]
    reference = "conventional" if design == "add" else "full"
    rows = []
    for data_type, label in DATA_TYPES.items():
        scenario = auc.loc[data_type, "scenario"]
        top = stability.loc[(scenario, name)]
        before = stability.loc[(reference, name), "mean"]
        rows.append(
            {
                "Data type": label,
                "Prediction (ROC-AUC)": auc.loc[data_type, "difference"],
                "p_low": auc.loc[data_type, "lower"],
                "p_high": auc.loc[data_type, "upper"],
                "Calibration error": ece.loc[data_type, "difference"],
                "Wrongly flagged (points)": fpr.loc[data_type, "difference"] * 100,
                "Thin-file gap (points)": gap.loc[data_type, "difference"] * 100,
                "Same top 10 reasons": top["mean"],
                "Stability change": top["mean"] - before,
            }
        )
    table = pd.DataFrame(rows)
    sign = 1 if design == "add" else -1
    best = table.loc[(sign * table["Prediction (ROC-AUC)"]).idxmax(), "Data type"]
    verb = "helps prediction most" if design == "add" else "is missed most when removed"
    st.markdown(
        f"**For {BORROWERS[borrower].lower()}, {best.lower()} {verb}.** "
        "Changes are against "
        + ("application details and external scores alone." if design == "add" else "the model with everything.")
    )
    _show_chart(_data_type_chart(table), f"credit_types_chart_{borrower}_{design}")
    shown = table.drop(columns=["p_low", "p_high"]).copy()
    shown["Prediction (ROC-AUC)"] = [
        f"{row['Prediction (ROC-AUC)']:+.4f} ({row.p_low:+.4f} to {row.p_high:+.4f})"
        for _, row in table.iterrows()
    ]
    st.dataframe(
        shown.style.format(
            {
                "Calibration error": "{:+.4f}",
                "Wrongly flagged (points)": "{:+.1f}",
                "Thin-file gap (points)": "{:+.1f}",
                "Same top 10 reasons": "{:.2f}",
                "Stability change": "{:+.2f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Prediction: change in ROC-AUC with its 95% interval; higher is better. Calibration "
        "error: lower is better. Wrongly flagged: change in the share of this group's good "
        "borrowers flagged as Higher risk, with the same 30% of all applicants flagged. "
        "Thin-file gap: change in how much more often thin-file borrowers are wrongly "
        "flagged than others; lower is fairer. Same top 10 reasons: overlap of the ten main "
        "SHAP reasons when the model is trained again on other data; 1.0 means identical."
    )
    if borrower == "thin_file":
        st.info(
            "Thin-file borrowers have no credit bureau record by definition. For them, adding "
            "bureau records only tells the model that the record is empty."
        )


def _data_type_chart(table: pd.DataFrame) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=table["Data type"],
            y=table["Prediction (ROC-AUC)"],
            marker={"color": BLUE, "cornerradius": 4},
            error_y={
                "type": "data",
                "symmetric": False,
                "array": table["p_high"] - table["Prediction (ROC-AUC)"],
                "arrayminus": table["Prediction (ROC-AUC)"] - table["p_low"],
                "color": INK,
                "thickness": 1.2,
                "width": 4,
            },
            customdata=table[["p_low", "p_high"]],
            hovertemplate=(
                "%{x}: %{y:+.4f}<br>95% interval %{customdata[0]:+.4f} to "
                "%{customdata[1]:+.4f}<extra></extra>"
            ),
        )
    )
    figure = _style(figure, height=360, y_title="Change in ROC-AUC", y_range=None)
    figure.update_yaxes(tickformat="+.3f", zeroline=True, zerolinecolor="#94a3b8")
    return figure


# ---------------------------------------------------------------- How reliable is it?


def _risk_level_chart(levels: pd.DataFrame) -> go.Figure:
    """Show how many applicants had difficulty in each risk level."""
    figure = go.Figure()
    for borrower_type, color in (("All", BLUE), ("Thin-file", ORANGE)):
        rows = levels[levels["borrower_type"] == borrower_type]
        figure.add_trace(
            go.Bar(
                x=rows["level"],
                y=rows["difficulty_rate"] * 100,
                name="All applicants" if borrower_type == "All" else "Thin-file borrowers",
                marker={"color": color, "cornerradius": 4},
                text=[f"{rate * 100:.0f}" for rate in rows["difficulty_rate"]],
                textposition="outside",
                textfont={"color": INK},
                cliponaxis=False,
                customdata=rows["applicants"],
                hovertemplate=(
                    "%{x} risk: %{y:.1f} of every 100<br>%{customdata:,} applicants"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        )
    figure = _style(figure, height=340, y_title="Had difficulty, per 100", y_range=[0, 25])
    figure.update_xaxes(title="Risk level given by the model")
    return figure


def _render_reliability_summary() -> None:
    """Answer the bank officer's question before the technical results."""
    levels = _load(f"{FORM_RUN}/risk_levels.csv")
    if levels is None:
        return
    levels = levels[levels["model"] == "With past behaviour"]
    everyone = levels[levels["borrower_type"] == "All"].set_index("level")
    total, difficulty = everyone["applicants"].sum(), everyone["recorded_difficulty"].sum()
    higher = everyone.loc["Higher"]

    def per_thousand(value: float) -> int:
        return round(1000 * value / total)

    st.info(
        "**Short answer:** use it to see which applications need a closer look. It is not "
        "accurate enough to approve or decline a loan on its own."
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Higher levels did have more payment difficulty**")
        _show_chart(_risk_level_chart(levels), "credit_home_levels")
    with right:
        st.markdown("**What happens with 1,000 applicants**")
        st.markdown(
            f"- **{per_thousand(difficulty)}** have payment difficulty.\n"
            f"- The model marks **{per_thousand(higher['applicants'])}** as Higher risk.\n"
            f"- Of those, **{per_thousand(higher['recorded_difficulty'])}** have difficulty "
            f"and **{per_thousand(higher['applicants'] - higher['recorded_difficulty'])}** "
            "do not.\n"
            f"- It misses **{per_thousand(difficulty - higher['recorded_difficulty'])}** "
            "who do have difficulty."
        )
        st.markdown(
            "**For you, this means:**\n"
            "- A Higher result is a reason to check more, not to decline.\n"
            "- A Lower result still needs your standard checks."
        )
    st.caption(
        f"The form's model with past behaviour, on {total:,} Home Credit applicants who were "
        "not used to train it. Higher risk means an estimate of 10% or more."
    )


def _render_form_models() -> None:
    metrics = _load(f"{FORM_RUN}/metrics.csv")
    study = _load(f"{STUDY_RUN}/metrics.csv")
    if metrics is None or study is None:
        return
    st.markdown("**The form's two models**")
    table = metrics.pivot(index="model", columns="borrower_type", values="roc_auc")
    table = table[["All test applicants", "Thin-file", "With bureau record"]]
    full = study[(study["model"] == MAIN_MODEL) & (study["scenario"] == "full")].iloc[0]
    table.loc["Research model with everything"] = [
        full["roc_auc"], full["roc_auc_thin_file"], full["roc_auc_with_record"]
    ]
    st.dataframe(
        table.reset_index(names="Model (ROC-AUC)").style.format(
            dict.fromkeys(table.columns, "{:.3f}")
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "The form asks for application details and 11 past-behaviour inputs. The research "
        "model also uses external credit scores and 75 past-behaviour features, which an "
        "officer cannot type in, so it ranks borrowers better."
    )


def _render_four_models() -> None:
    study = _load(f"{STUDY_RUN}/metrics.csv")
    if study is None:
        return
    st.markdown("**Four types of model**")
    borrower = _borrower_choice("credit_models_borrower")
    rows = study[study["scenario"].isin(FEATURE_SETS)].copy()
    rows["Features"] = rows["scenario"].map(FEATURE_SETS)
    table = rows[
        ["model", "Features", f"roc_auc_{borrower}", f"brier_{borrower}", f"ece_{borrower}"]
    ].set_axis(["Model", "Features", "ROC-AUC", "Brier score", "Calibration error"], axis=1)
    order = {name: index for index, name in enumerate(FEATURE_SETS.values())}
    table = table.sort_values(["Features", "Model"], key=lambda c: c.map(order) if c.name == "Features" else c)
    st.dataframe(
        table.style.format(dict.fromkeys(["ROC-AUC", "Brier score", "Calibration error"], "{:.3f}")),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "ROC-AUC measures how well a model ranks borrowers by risk: 0.5 is guessing and 1.0 "
        "is perfect. Brier score and calibration error: lower is better. Every model was "
        "calibrated on validation data and tested on the same 61,503 applicants."
    )


def _calibration_chart(bins: pd.DataFrame) -> go.Figure:
    figure = go.Figure(
        go.Scatter(
            x=[0, 0.6], y=[0, 0.6], mode="lines", name="Perfect prediction",
            line={"color": "#94a3b8", "width": 2, "dash": "dash"}, hoverinfo="skip",
        )
    )
    for borrower_type, color in TYPE_COLORS.items():
        rows = bins[(bins["borrower_type"] == borrower_type) & (bins["applicants"] >= 100)]
        figure.add_trace(
            go.Scatter(
                x=rows["mean_predicted"],
                y=rows["observed_rate"],
                mode="lines+markers",
                name="Thin-file borrowers" if borrower_type == "thin-file" else "With a bureau record",
                line={"color": color, "width": 2},
                marker={"size": 9, "line": {"color": SURFACE, "width": 2}},
                customdata=rows["applicants"],
                hovertemplate=(
                    "Predicted %{x:.1%}, actual %{y:.1%}<br>%{customdata:,} applicants"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        )
    figure = _style(figure, height=380, y_title="Actual difficulty rate", y_range=[0, 0.6])
    figure.update_xaxes(title="Predicted risk", range=[0, 0.6], tickformat=".0%")
    figure.update_yaxes(tickformat=".0%")
    return figure


def render_model_results() -> None:
    """Show how reliable the form is, then the four-model comparison."""
    _render_reliability_summary()
    st.divider()
    _render_form_models()
    _render_four_models()
    bins = _load(f"{STUDY_RUN}/calibration_by_group.csv")
    if bins is None:
        return
    st.markdown("**Are the percentages realistic for thin-file borrowers?**")
    scenario = st.selectbox(
        "Features", list(FEATURE_SETS), format_func=FEATURE_SETS.get, index=2,
        key="credit_calibration_set",
    )
    chosen = bins[(bins["model"] == MAIN_MODEL) & (bins["scenario"] == scenario)]
    _show_chart(_calibration_chart(chosen), "credit_home_calibration")
    st.caption(
        "LightGBM. Closer to the dashed line is better. Points with fewer than 100 "
        "applicants are hidden."
    )


# ---------------------------------------------------------------- Is it fair?


FAIRNESS_VIEWS = {
    "borrower type": ("borrower type", "all", "Thin-file against others"),
    "age": ("age", "all", "Age, all applicants"),
    "gender": ("gender", "all", "Gender, all applicants"),
    "age thin": ("age", "thin-file", "Age, thin-file borrowers only"),
    "gender thin": ("gender", "thin-file", "Gender, thin-file borrowers only"),
}
GAP_MEASURES = {
    "thin_file_fpr_gap": "Thin-file against others",
    "age_fpr_gap": "Age, all applicants",
    "gender_fpr_gap": "Gender, all applicants",
    "age_fpr_gap_thin_file": "Age, thin-file only",
    "gender_fpr_gap_thin_file": "Gender, thin-file only",
}


def _group_chart(rates: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for column, label, color in (
        ("false_positive_rate", "Wrongly flagged (had no difficulty)", ORANGE),
        ("true_positive_rate", "Correctly flagged (had difficulty)", BLUE),
    ):
        figure.add_trace(
            go.Bar(
                x=rates["group"],
                y=rates[column],
                name=label,
                marker={"color": color, "cornerradius": 4},
                text=[f"{value:.0%}" for value in rates[column]],
                textposition="outside",
                textfont={"color": INK},
                cliponaxis=False,
                hovertemplate="%{x}: %{y:.1%}<extra>%{fullData.name}</extra>",
            )
        )
    figure = _style(figure, height=380, y_title="Share flagged as Higher risk", y_range=[0, 1.05])
    figure.update_xaxes(type="category")
    figure.update_yaxes(tickformat=".0%")
    return figure


def render_fairness_results() -> None:
    """Show error rates by group, and how each data type changes the gaps."""
    groups = _load(f"{STUDY_RUN}/fairness_by_group.csv")
    changes = _load(f"{STUDY_RUN}/paired_differences.csv")
    if groups is None or changes is None:
        return
    left, right = st.columns(2)
    scenario = left.selectbox(
        "Features", list(FEATURE_SETS), format_func=FEATURE_SETS.get, index=2,
        key="credit_fairness_set",
    )
    view = right.selectbox(
        "Compare", list(FAIRNESS_VIEWS), format_func=lambda v: FAIRNESS_VIEWS[v][2],
        key="credit_fairness_view",
    )
    attribute, scope, _ = FAIRNESS_VIEWS[view]
    rates = groups[
        (groups["model"] == MAIN_MODEL)
        & (groups["scenario"] == scenario)
        & (groups["attribute"] == attribute)
        & (groups["scope"] == scope)
        & groups["enough_rows"]
    ].copy()
    rates["group"] = rates["group"].astype(str).replace(GENDERS)
    if attribute == "age":
        rates = rates.sort_values("group")
    ordered = rates.sort_values("false_positive_rate")["group"]
    spread = rates["false_positive_rate"].max() - rates["false_positive_rate"].min()
    st.markdown(
        "Among applicants who had **no** payment difficulty, "
        f"**{ordered.iloc[-1]}** were wrongly flagged most often and **{ordered.iloc[0]}** "
        f"least often: a gap of **{spread * 100:.0f} percentage points**."
    )
    _show_chart(_group_chart(rates), "credit_home_fairness")
    st.caption(
        "LightGBM, with the same 30% of all applicants flagged as Higher risk. Equal bars of "
        "the same colour would mean equal treatment. Groups with fewer than 30 applicants "
        "with or without difficulty are left out."
    )

    st.markdown("**Does each data type make the gaps bigger or smaller?**")
    added = changes[
        (changes["model"] == MAIN_MODEL)
        & changes["scenario"].str.startswith("conventional + ")
        & changes["measure"].isin(GAP_MEASURES)
    ].copy()
    added["text"] = [
        f"{row.difference * 100:+.1f} ({row.lower * 100:+.1f} to {row.upper * 100:+.1f})"
        for row in added.itertuples()
    ]
    table = added.pivot(index="data_type", columns="measure", values="text")
    table = table.loc[list(DATA_TYPES), list(GAP_MEASURES)].rename(index=DATA_TYPES, columns=GAP_MEASURES)
    st.dataframe(table.reset_index(names="Data type added"), hide_index=True, width="stretch")
    st.caption(
        "Change in the gap in wrongly flagged applicants, in percentage points, with 95% "
        "intervals, when one data type is added to application details and external "
        "scores. A negative number means a smaller, fairer gap."
    )
    st.info(
        "**For you, this means:** take extra care before declining applicants from a group "
        "that is wrongly flagged more often. Age and gender are never used to score an "
        "applicant, but gaps can still appear because other details differ between groups."
    )


# ---------------------------------------------------------------- Why? (SHAP)


def _importance_chart(rows: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for borrower_type, color in TYPE_COLORS.items():
        part = rows[rows["borrower_type"] == borrower_type]
        figure.add_trace(
            go.Bar(
                x=part["share_of_total"] * 100,
                y=part["label"],
                orientation="h",
                name="Thin-file borrowers" if borrower_type == "thin-file" else "With a bureau record",
                marker={"color": color, "cornerradius": 4},
                hovertemplate="%{y}: %{x:.1f}% of all SHAP<extra>%{fullData.name}</extra>",
            )
        )
    figure = _style(figure, height=520, y_title="", y_range=None)
    figure.update_layout(margin={"l": 320, "r": 30, "t": 45}, barmode="group", bargap=0.25)
    figure.update_xaxes(title="Share of all SHAP importance (%)", showgrid=True, gridcolor=GRID)
    figure.update_yaxes(showgrid=False, tickfont={"color": INK}, automargin=True, autorange="reversed")
    return figure


def render_explanation_results() -> None:
    """Show which features and data types drive risk, and how stable that is."""
    importance = _load(f"{STUDY_RUN}/shap_importance.csv")
    stability = _load(f"{STUDY_RUN}/explanation_stability.csv")
    if importance is None or stability is None:
        return
    st.markdown(
        "SHAP values show how much each feature moves a prediction. These results are for "
        "the LightGBM model with everything. For one applicant, see **Why this result?** "
        "after you assess an application."
    )
    full = importance[(importance["model"] == MAIN_MODEL) & (importance["scenario"] == "full")].copy()
    full["label"] = full["feature"].map(_feature_name)
    full["data type"] = full["feature"].map(_feature_type)
    top = full.groupby("feature")["share_of_total"].mean().nlargest(12).index
    st.markdown("**The 12 features that matter most**")
    _show_chart(_importance_chart(full[full["feature"].isin(top)].set_index("feature").loc[top].reset_index()), "credit_home_shap")

    st.markdown("**Which data types matter most?**")
    shares = full.pivot_table(index="data type", columns="borrower_type", values="share_of_total", aggfunc="sum")
    shares = shares[list(TYPE_COLORS)].set_axis(["Thin-file borrowers", "With a bureau record"], axis=1)
    st.dataframe(
        (shares.sort_values("Thin-file borrowers", ascending=False) * 100)
        .reset_index(names="Data type")
        .style.format(dict.fromkeys(shares.columns, "{:.0f}%")),
        hide_index=True,
        width="stretch",
    )
    st.caption("Share of all SHAP importance. Each column adds up to 100%.")

    st.markdown("**Would the same reasons appear if the model were trained again?**")
    summary = stability.groupby(["scenario", "borrower_type"])[["rank_correlation", "top_10_overlap"]].mean()
    rows = []
    for scenario in [*FEATURE_SETS, *(f"conventional + {t}" for t in DATA_TYPES)]:
        label = FEATURE_SETS.get(scenario) or "Add " + DATA_TYPES[scenario.removeprefix("conventional + ")].lower()
        rows.append(
            {
                "Features": label,
                **{
                    f"{'Thin-file' if t == 'thin-file' else 'Others'}: {m}": summary.loc[(scenario, t), c]
                    for t in TYPE_COLORS
                    for m, c in (("ranking", "rank_correlation"), ("top 10", "top_10_overlap"))
                },
            }
        )
    table = pd.DataFrame(rows)
    st.dataframe(
        table.style.format(dict.fromkeys(table.columns[1:], "{:.2f}")),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Average agreement between five models, each trained on a different 70% of the "
        "training data, explained on the same 1,000 thin-file and 1,000 other applicants. "
        "1.0 means identical. SHAP shows what the model used; it does not prove what causes "
        "a person to miss payments."
    )
