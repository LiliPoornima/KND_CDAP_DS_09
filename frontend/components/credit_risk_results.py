"""Saved Component 1 results shown in the Home page's Credit Risk section."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.components.credit_risk_cross_country import (
    BLUE,
    GRID,
    INK,
    ORANGE,
    SURFACE,
    TEAL,
    _load_table,
    _show_chart,
    _style,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = PROJECT_ROOT / "outputs" / "credit_risk"
HOME_RUN = "home_credit/completion_run"
THIN_FILE_RUN = "home_credit/application_model"
STUDY_RUN = "home_credit/feature_group_study"

THIN_FILE = "Thin-file model"
FOREST = "Full-history Random Forest"
LOGISTIC = "Full-history Logistic Regression"
MODEL_COLORS = {THIN_FILE: ORANGE, FOREST: BLUE, LOGISTIC: TEAL}
MODEL_SYMBOLS = {THIN_FILE: "diamond", FOREST: "circle", LOGISTIC: "square"}
MODEL_FILE_KEYS = {FOREST: "random_forest", LOGISTIC: "logistic_regression"}
GROUP_FILE_KEYS = {"Age": "age_years", "Gender": "code_gender"}

STUDY_COLORS = {"Logistic Regression": TEAL, "Random Forest": BLUE, "LightGBM": ORANGE}
BEHAVIOUR_GROUPS = {
    "bureau_history": "Loans at other lenders",
    "previous_applications": "Past loan applications",
    "installment_payments": "Past installment payments",
    "pos_cash_loans": "Past store and cash loans",
    "credit_card_use": "Credit card use",
}

GENDERS = {"F": "Women", "M": "Men"}
FEATURES = {
    "MEAN_EXTERNAL_SCORE": "Average external credit score",
    "EXT_SOURCE_1": "External credit score 1",
    "EXT_SOURCE_2": "External credit score 2",
    "EXT_SOURCE_3": "External credit score 3",
    "CREDIT_TO_GOODS_RATIO": "Loan amount relative to goods value",
    "INSTALLMENT_LATE_RATE": "Share of past installments paid late",
    "INSTALLMENT_MEAN_LATE_DAYS": "Average days late on past installments",
    "PREVIOUS_CREDIT_TO_APPLICATION_AMOUNT_RATIO": "Past credit relative to amount applied for",
    "BUREAU_MEAN_CREDIT_AGE_DAYS": "Average age of bureau credits",
    "BUREAU_DEBT_TO_CREDIT_RATIO": "Bureau debt relative to credit",
}


def _load(relative: str) -> pd.DataFrame | None:
    """Load one saved table, or say which file is missing."""

    path = RESULTS_ROOT / relative
    if not path.is_file():
        st.info(f"This result has not been generated yet: `{relative}`")
        return None
    return _load_table(str(path), path.stat().st_mtime_ns)


def _load_model_table() -> pd.DataFrame | None:
    """Return test results for the three Home Credit models, one row each."""

    full = _load(f"{HOME_RUN}/metrics/model_comparison.csv")
    thin = _load(f"{THIN_FILE_RUN}/metrics.csv")
    if full is None or thin is None:
        return None
    columns = {
        "Test ROC-AUC": ("ROC-AUC", "roc_auc"),
        "Test PR-AUC": ("PR-AUC", "pr_auc_average_precision"),
        "Test precision": ("Precision", "precision"),
        "Test recall": ("Recall", "recall"),
        "Test F1-score": ("F1", "f1_score"),
        "Test Brier score": ("Brier score", "brier_score"),
        "Test expected calibration error": (
            "Calibration error",
            "expected_calibration_error",
        ),
        "Validation-selected threshold": ("Cutoff", "threshold"),
    }
    table = (
        full.set_index("Model")[list(columns)]
        .rename(columns={name: label for name, (label, _) in columns.items()})
        .rename(index={"Random Forest": FOREST, "Logistic Regression": LOGISTIC})
    )
    row = thin.set_index("sample").loc["All test applicants"]
    table.loc[THIN_FILE] = {label: row[key] for label, key in columns.values()}
    return table.loc[list(MODEL_COLORS)]


def _load_group_changes(design: str) -> pd.DataFrame | None:
    """Return ROC-AUC changes for the behavioural groups in one design."""

    table = _load(f"{STUDY_RUN}/feature_group_changes.csv")
    if table is None:
        return None
    return table[
        (table["design"] == design)
        & (table["metric"] == "roc_auc")
        & table["feature_group"].isin(BEHAVIOUR_GROUPS)
    ]


def render_key_results() -> None:
    """Show the main finding: four checks side by side for each model."""

    metrics = _load(f"{STUDY_RUN}/scenario_metrics.csv")
    stability = _load(f"{STUDY_RUN}/explanation_stability.csv")
    if metrics is None or stability is None:
        return
    models = list(STUDY_COLORS)
    by_scenario = metrics.set_index(["scenario", "model"])
    full = by_scenario.loc["full"].loc[models]
    conventional = by_scenario.loc["conventional_only"].loc[models]
    stable = stability.set_index("model").loc[models]
    st.markdown("**Main result: accuracy, realistic risk, fairness, and stable reasons together**")
    table = pd.DataFrame(
        {
            "Model": models,
            "Ranking without past behaviour": conventional["roc_auc"].to_numpy(),
            "Ranking with past behaviour": full["roc_auc"].to_numpy(),
            "Calibration error": full["calibration_error_calibrated"].to_numpy(),
            "Age gap, wrongly flagged": full["age_false_positive_rate_gap"].to_numpy() * 100,
            "Same top 10 reasons": stable["mean_top_k_jaccard_overlap"].to_numpy(),
        }
    )
    formats = dict.fromkeys(table.columns[1:], "{:.3f}")
    formats["Age gap, wrongly flagged"] = "{:.0f} points"
    formats["Same top 10 reasons"] = "{:.2f}"
    st.dataframe(table.style.format(formats), hide_index=True, width="stretch")
    st.caption(
        "Ranking is ROC-AUC: 0.5 is guessing and 1.0 is perfect. For calibration error and "
        "the age gap, lower is better. Each model flags a different share of applicants, so "
        "the age gaps are a guide, not a strict ranking. Calibration error is measured after a correction "
        "fitted on validation data. The last column is the overlap in the ten most "
        "important features when a model is trained again on other data; 1.0 means identical."
    )


def _score_chart(models: pd.DataFrame) -> go.Figure:
    measures = ["ROC-AUC", "PR-AUC", "F1"]
    figure = go.Figure()
    for model, color in MODEL_COLORS.items():
        values = models.loc[model, measures]
        figure.add_trace(
            go.Bar(
                x=measures,
                y=values,
                name=model,
                marker={"color": color, "cornerradius": 4},
                text=[f"{value:.2f}" for value in values],
                textposition="outside",
                textfont={"color": INK},
                cliponaxis=False,
                hovertemplate="%{x}: %{y:.3f}<extra>%{fullData.name}</extra>",
            )
        )
    return _style(figure, height=400, y_title="Score", y_range=[0, 1])


def _calibration_chart(tables: dict[str, pd.DataFrame]) -> go.Figure:
    figure = go.Figure(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect prediction",
            line={"color": "#94a3b8", "width": 2, "dash": "dash"},
            hoverinfo="skip",
        )
    )
    for model, table in tables.items():
        # Points based on very few applicants jump around and mislead.
        table = table[table["count"] >= 100]
        figure.add_trace(
            go.Scatter(
                x=table["mean_predicted_probability"],
                y=table["observed_rate"],
                mode="lines+markers",
                name=model,
                line={"color": MODEL_COLORS[model], "width": 2},
                marker={
                    "size": 9,
                    "symbol": MODEL_SYMBOLS[model],
                    "line": {"color": SURFACE, "width": 2},
                },
                customdata=table["count"],
                hovertemplate=(
                    "Predicted %{x:.1%}, actual %{y:.1%}"
                    "<br>%{customdata:,} applicants<extra>%{fullData.name}</extra>"
                ),
            )
        )
    figure = _style(figure, height=400, y_title="Actual difficulty rate", y_range=[0, 1])
    figure.update_xaxes(title="Predicted risk", range=[0, 1], tickformat=".0%")
    figure.update_yaxes(tickformat=".0%")
    return figure


def _risk_level_chart(levels: pd.DataFrame, overall: float) -> go.Figure:
    """Show how many applicants had difficulty in each risk level."""

    figure = go.Figure(
        go.Bar(
            x=levels["level"],
            y=levels["difficulty_rate"] * 100,
            marker={"color": BLUE, "cornerradius": 4},
            text=[f"{rate * 100:.0f}" for rate in levels["difficulty_rate"]],
            textposition="outside",
            textfont={"color": INK},
            cliponaxis=False,
            customdata=levels["applicants"],
            hovertemplate=(
                "%{x} risk: %{y:.1f} of every 100"
                "<br>%{customdata:,} applicants<extra></extra>"
            ),
        )
    )
    figure = _style(figure, height=340, y_title="Had difficulty, per 100", y_range=[0, 20])
    figure.add_hline(
        y=overall * 100,
        line={"color": "#64748b", "width": 2, "dash": "dash"},
        annotation={"text": f"Overall: {overall * 100:.0f}", "font": {"color": INK}},
        annotation_position="top left",
    )
    figure.update_xaxes(title="Risk level given by the model")
    return figure


def _render_reliability_summary() -> None:
    """Answer the bank officer's question before the technical results."""

    levels = _load(f"{THIN_FILE_RUN}/risk_levels.csv")
    if levels is None:
        return
    total = levels["applicants"].sum()
    difficulty = levels["recorded_difficulty"].sum()
    higher = levels.set_index("level").loc["Higher"]

    def per_thousand(value: float) -> int:
        return round(1000 * value / total)

    st.info(
        "**Short answer:** use it to see which applications need a closer look. It is not "
        "accurate enough to approve or decline a loan on its own."
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Higher levels did have more payment difficulty**")
        _show_chart(_risk_level_chart(levels, difficulty / total), "credit_home_levels")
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
        f"Based on {total:,} Home Credit applicants who were not used to train the model."
    )


def render_model_results() -> None:
    """Show how reliable the form's model is, then the technical results."""

    _render_reliability_summary()
    st.divider()
    st.subheader("Research results")
    render_key_results()

    models = _load_model_table()
    thin = _load(f"{THIN_FILE_RUN}/metrics.csv")
    ablation = _load(f"{HOME_RUN}/metrics/feature_ablation.csv")
    calibration = {THIN_FILE: _load(f"{THIN_FILE_RUN}/calibration_bins.csv")}
    for model, key in MODEL_FILE_KEYS.items():
        calibration[model] = _load(f"{HOME_RUN}/metrics/{key}_calibration_bins.csv")
    if any(table is None for table in (models, thin, ablation, *calibration.values())):
        return

    thin = thin.set_index("sample")
    everyone = thin.loc["All test applicants"]
    st.markdown(
        f"Results for **{int(everyone['applicants']):,} Home Credit test applicants**, of "
        f"whom {everyone['recorded_difficulty'] / everyone['applicants']:.1%} had recorded "
        "payment difficulty. The **thin-file model** uses application details only and is "
        "the model behind the applicant form. The **full-history models** also use "
        "external scores and past credit records."
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Credit history improves prediction**")
        st.caption("Higher is better for all three scores.")
        _show_chart(_score_chart(models), "credit_home_scores")
    with right:
        st.markdown("**The thin-file model's risk levels are realistic for most applicants**")
        st.caption(
            "Closer to the dashed line is better. Points with fewer than 100 "
            "applicants are hidden."
        )
        _show_chart(_calibration_chart(calibration), "credit_home_calibration")
    st.dataframe(
        models.reset_index(names="Model").style.format(
            {column: "{:.3f}" for column in models.columns}
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "For Brier score and calibration error, lower is better. Each cutoff was "
        "chosen on validation data. Only the thin-file model's probabilities were "
        "corrected after training, so its risk levels are not a like-for-like "
        "comparison with the other two."
    )

    st.subheader("What this means for thin-file borrowers")
    scenario = ablation.set_index("Scenario")["Test ROC-AUC"]
    points = [
        "Without credit history, the model ranks borrowers only moderately well: "
        f"ROC-AUC is {models.loc[THIN_FILE, 'ROC-AUC']:.3f}, against "
        f"{models.loc[FOREST, 'ROC-AUC']:.3f} for the same model type with history.",
        f"At its cutoff it finds {everyone['recall']:.0%} of applicants who had payment "
        f"difficulty. Of the applicants it flags, {everyone['precision']:.0%} had difficulty.",
        "Removing only past repayment records, and keeping the external scores, lowers "
        f"the full Random Forest from {scenario['full']:.3f} to "
        f"{scenario['without_prior_repayment_history']:.3f}.",
    ]
    bins = calibration[THIN_FILE]
    high = bins[(bins["bin"] >= 3) & (bins["count"] > 0)]
    points.append(
        "Estimates above 30% are rare and unreliable: "
        f"{int(high['count'].sum())} test applicants scored that high, and only "
        f"{(high['count'] * high['observed_rate']).sum():.0f} had difficulty."
    )
    if "No linked credit history" in thin.index:
        none = thin.loc["No linked credit history"]
        points.append(
            f"Only {int(none['applicants'])} test applicants had no linked credit history "
            f"at all ({int(none['recorded_difficulty'])} with difficulty). ROC-AUC was "
            f"{none['roc_auc']:.3f} for them, but the group is too small for a firm conclusion."
        )
    st.markdown("\n".join(f"- {point}" for point in points))
    st.caption(
        "Home Credit has no mobile, telecom, or utility payment data. The thin-file "
        "model relies on application details such as income, employment, and housing."
    )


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
    figure = _style(figure, height=380, y_title="Share flagged", y_range=[0, 1.05])
    figure.update_xaxes(type="category")
    figure.update_yaxes(tickformat=".0%")
    return figure


def _load_group_tables(
    model: str, attribute: str
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Return group rates and gap intervals for one model and attribute."""

    if model == THIN_FILE:
        tables = [
            _load(f"{THIN_FILE_RUN}/group_rates.csv"),
            _load(f"{THIN_FILE_RUN}/group_gaps.csv"),
        ]
        # These files hold both attributes.
        return tuple(
            None if table is None else table[table["attribute"] == attribute.lower()]
            for table in tables
        )
    prefix = f"{HOME_RUN}/metrics/{MODEL_FILE_KEYS[model]}_{GROUP_FILE_KEYS[attribute]}"
    return _load(f"{prefix}_fairness.csv"), _load(f"{prefix}_gap_confidence_intervals.csv")


def render_fairness_results() -> None:
    """Show error rates by age and gender for the Home Credit models."""

    left, right = st.columns(2)
    model = left.selectbox("Model", list(MODEL_COLORS), key="credit_home_fairness_model")
    attribute = right.selectbox(
        "Compare by", list(GROUP_FILE_KEYS), key="credit_home_fairness_group"
    )
    rates, gaps = _load_group_tables(model, attribute)
    if rates is None or gaps is None:
        return
    rates = rates[rates["sample_sufficient"]].copy()
    rates["group"] = rates["group"].astype(str).replace(GENDERS)
    gap = gaps.set_index("metric").loc["false_positive_rate_difference"]
    ordered = rates.sort_values("false_positive_rate")["group"]

    st.markdown(
        "Among applicants who had **no** payment difficulty, "
        f"**{ordered.iloc[-1]}** applicants were wrongly flagged most often and "
        f"**{ordered.iloc[0]}** least often. The gap is "
        f"**{gap['estimate'] * 100:.0f} percentage points** "
        f"(95% interval {gap['lower'] * 100:.0f} to {gap['upper'] * 100:.0f})."
    )
    _show_chart(_group_chart(rates), "credit_home_fairness")
    st.caption(
        "Equal bars of the same colour would mean equal treatment on that measure. "
        "Groups with too few applicants are left out."
    )
    with st.expander("Group sizes and 95% intervals"):
        shares = ["Had difficulty", "Flagged", "Correctly flagged", "Wrongly flagged"]
        st.dataframe(
            rates[
                ["group", "n", "outcome_rate", "selection_rate",
                 "true_positive_rate", "false_positive_rate"]
            ]
            .set_axis(["Group", "Applicants", *shares], axis=1)
            .style.format({"Applicants": "{:,}", **{name: "{:.1%}" for name in shares}}),
            hide_index=True,
            width="stretch",
        )
        names = {
            "selection_rate_difference": "Flagged",
            "true_positive_rate_difference": "Correctly flagged",
            "false_positive_rate_difference": "Wrongly flagged",
        }
        table = gaps[gaps["metric"].isin(names)].copy()
        table["metric"] = table["metric"].map(names)
        columns = ["Largest gap", "95% lower", "95% upper"]
        st.dataframe(
            table[["metric", "estimate", "lower", "upper"]]
            .set_axis(["Measure", *columns], axis=1)
            .style.format({name: "{:.3f}" for name in columns}),
            hide_index=True,
            width="stretch",
        )
    st.info(
        "**For you, this means:** take extra care before declining applicants from a group "
        "that is wrongly flagged more often. Age and gender are never used to score an "
        "applicant, but gaps can still appear "
        "because other details differ between groups. The **Extra check: other countries** tab "
        "compares thin-file borrowers with those who have a history."
    )


def _feature_group_chart(changes: pd.DataFrame) -> go.Figure:
    """Show how much each behavioural group adds, with 95% intervals."""

    figure = go.Figure()
    for model, color in STUDY_COLORS.items():
        rows = changes[changes["model"] == model].set_index("feature_group")
        rows = rows.loc[list(BEHAVIOUR_GROUPS)]
        figure.add_trace(
            go.Bar(
                x=list(BEHAVIOUR_GROUPS.values()),
                y=rows["change"],
                name=model,
                marker={"color": color, "cornerradius": 4},
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": rows["upper"] - rows["change"],
                    "arrayminus": rows["change"] - rows["lower"],
                    "color": INK,
                    "thickness": 1.2,
                    "width": 3,
                },
                customdata=rows[["lower", "upper"]],
                hovertemplate=(
                    "%{x}: %{y:+.4f}<br>95% interval %{customdata[0]:+.4f} to "
                    "%{customdata[1]:+.4f}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    figure = _style(figure, height=400, y_title="Gain in ROC-AUC", y_range=None)
    figure.update_yaxes(tickformat="+.3f")
    return figure


def _render_feature_groups() -> None:
    """Show which past-behaviour records add the most."""

    added = _load_group_changes("add")
    removed = _load_group_changes("remove")
    if added is None or removed is None:
        return
    average = added.groupby("feature_group")["change"].mean()
    best = average.idxmax()
    st.markdown("**Which past-behaviour records help most?**")
    st.markdown(
        f"Adding **{BEHAVIOUR_GROUPS[best].lower()}** to application details and external "
        f"scores helps most on average: ROC-AUC rises by {average[best]:.3f}. The differences "
        "between groups are small, so no single group is a clear winner."
    )
    _show_chart(_feature_group_chart(added), "credit_home_feature_groups")
    st.caption(
        "Each bar adds one group on its own. Lines show 95% intervals. The groups overlap, "
        "so the gains cannot be added together."
    )
    with st.expander("What is lost when one group is removed from the full model?"):
        table = removed.pivot(index="feature_group", columns="model", values="change")
        table = table.loc[list(BEHAVIOUR_GROUPS), list(STUDY_COLORS)].rename(BEHAVIOUR_GROUPS)
        st.dataframe(
            table.reset_index(names="Group removed").style.format(
                dict.fromkeys(STUDY_COLORS, "{:+.4f}")
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption("Change in ROC-AUC. A negative number means the model got worse.")


def render_explanation_results() -> None:
    """Show which features matter overall and how stable that answer is."""

    importance = _load(f"{HOME_RUN}/explainability/random_forest_global_shap_importance.csv")
    if importance is None:
        return
    st.markdown(
        "SHAP values show how much each feature moves a prediction. This chart covers "
        "the **full-history Random Forest**. For a single applicant, scored by the "
        "thin-file model, see **Why this result?** after you assess an application."
    )
    top = importance.nlargest(10, "mean_absolute_shap").sort_values("mean_absolute_shap")
    names = top["feature"].str.split("__", n=1).str[-1]
    figure = go.Figure(
        go.Bar(
            x=top["mean_absolute_shap"] * 100,
            y=names.map(FEATURES).fillna(names),
            orientation="h",
            marker={"color": BLUE, "cornerradius": 4},
            text=[f"{value * 100:.1f}" for value in top["mean_absolute_shap"]],
            textposition="outside",
            textfont={"color": INK},
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.2f} percentage points<extra></extra>",
        )
    )
    figure = _style(figure, height=430, y_title="", y_range=None)
    figure.update_layout(margin={"l": 300, "r": 45, "t": 15})
    figure.update_xaxes(
        title="Average effect on predicted risk (percentage points)",
        showgrid=True,
        gridcolor=GRID,
    )
    figure.update_yaxes(showgrid=False, tickfont={"color": INK}, automargin=True)
    st.markdown("**External credit scores matter most**")
    _show_chart(figure, "credit_home_shap")

    _render_feature_groups()

    st.markdown("**Are the explanations stable?**")
    within = _load(f"{STUDY_RUN}/explanation_stability.csv")
    between = _load(f"{STUDY_RUN}/explanation_agreement.csv")
    if within is None or between is None:
        return
    rank, top = "mean_spearman_rank_correlation", "mean_top_k_jaccard_overlap"
    table = pd.concat(
        [
            within.assign(Comparison=within["model"] + ", trained again on other data"),
            between.assign(Comparison=between["model_a"] + " against " + between["model_b"]),
        ]
    )[["Comparison", rank, top]].set_axis(
        ["Comparison", "Feature ranking agreement", "Top 10 overlap"], axis=1
    )
    st.dataframe(
        table.style.format(dict.fromkeys(table.columns[1:], "{:.2f}")),
        hide_index=True,
        width="stretch",
    )
    st.markdown(
        f"The same type of model gives similar reasons when it is trained again (top 10 "
        f"overlap {within[top].min():.2f} to {within[top].max():.2f}). Different types of "
        f"model agree less ({between[top].min():.2f} to {between[top].max():.2f})."
    )
    st.caption(
        "1.0 means identical. Each model was trained on five different 70% samples of the "
        "training data. SHAP describes the model and does not show what causes difficulty."
    )
