"""Cross-country (Bondora) results for the Component 1 Credit Risk page."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = PROJECT_ROOT / "outputs" / "credit_risk" / "bondora"
RESULT_FILES = {
    "metrics": "country_transfer/transfer_metrics.csv",
    "differences": "country_transfer/transfer_differences.csv",
    "groups": "transfer_fairness_shap/fairness_by_group.csv",
    "gaps": "transfer_fairness_shap/fairness_gaps.csv",
    "shap": "transfer_fairness_shap/shap_importance.csv",
    "adaptation": "local_adaptation/adaptation_summary.csv",
}

COUNTRIES = {"EST": "Estonia", "FIN": "Finland", "ESP": "Spain"}
SCENARIOS = {
    "home_country": "Trained in the same country",
    "unseen_country": "Trained in the other two countries",
}
STRATEGIES = {
    "transfer_only": "Foreign model, unchanged",
    "recalibrated": "Foreign model, recalibrated",
    "combined": "Foreign and local loans combined",
    "local_only": "Local loans only (LightGBM)",
    "local_only_logistic": "Local loans only (Logistic Regression)",
    "full_local": "All local loans",
}
FEATURES = {
    "loan_to_income": "Loan amount relative to income",
    "instalment_to_income": "Instalment relative to income",
    "debt_to_income": "Debt payments relative to income",
    "income_to_national_average": "Income relative to national average",
    "loan_term_months": "Loan term",
    "existing_liability_count": "Number of existing debts",
    "employment_years": "Years with current employer",
    "owns_home": "Owns a home",
    "previous_loan_count": "Number of previous loans",
    "previous_loans_to_income": "Previous loans relative to income",
}

INK, MUTED, GRID, SURFACE = "#172b4d", "#64748b", "#e2e8f0", "#ffffff"
BLUE, ORANGE, TEAL = "#1769aa", "#c2570c", "#0d9488"
COUNTRY_COLORS = {"EST": BLUE, "FIN": ORANGE, "ESP": TEAL}
COUNTRY_SYMBOLS = {"EST": "circle", "FIN": "square", "ESP": "diamond"}


@st.cache_data(show_spinner=False)
def _load_table(path_string: str, modified_ns: int) -> pd.DataFrame:
    del modified_ns  # Part of the cache key, so new results are picked up.
    return pd.read_csv(path_string)


def _load_results() -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Return the saved tables and the names of any missing files."""

    tables, missing = {}, []
    for name, relative in RESULT_FILES.items():
        path = RESULTS_ROOT / relative
        if path.is_file():
            tables[name] = _load_table(str(path), path.stat().st_mtime_ns)
        else:
            missing.append(relative)
    return tables, missing


def _style(figure: go.Figure, *, height: int, y_title: str, y_range: list) -> go.Figure:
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
        title=y_title,
        range=y_range,
        gridcolor=GRID,
        zeroline=False,
        tickfont={"color": MUTED},
    )
    return figure


def _show_chart(figure: go.Figure, key: str) -> None:
    st.plotly_chart(
        figure,
        theme=None,
        key=key,
        config={"displayModeBar": False},
    )


def _ranking_chart(metrics: pd.DataFrame) -> go.Figure:
    """Show home and unseen ROC-AUC for one model as connected points."""

    table = metrics.pivot(index="country", columns="scenario", values="roc_auc")
    figure = go.Figure()
    for code in COUNTRIES:
        figure.add_trace(
            go.Scatter(
                x=[COUNTRIES[code]] * 2,
                y=table.loc[code, list(SCENARIOS)],
                mode="lines",
                line={"color": "#94a3b8", "width": 2},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    for scenario, color, symbol in (
        ("home_country", BLUE, "circle"),
        ("unseen_country", ORANGE, "diamond"),
    ):
        values = table.loc[list(COUNTRIES), scenario]
        figure.add_trace(
            go.Scatter(
                x=list(COUNTRIES.values()),
                y=values,
                mode="markers+text",
                name=SCENARIOS[scenario],
                marker={
                    "color": color,
                    "symbol": symbol,
                    "size": 13,
                    "line": {"color": SURFACE, "width": 2},
                },
                text=[f"{value:.2f}" for value in values],
                textposition="middle right",
                textfont={"color": INK},
                hovertemplate="%{x}: ROC-AUC %{y:.3f}<extra>%{fullData.name}</extra>",
            )
        )
    figure = _style(figure, height=360, y_title="ROC-AUC", y_range=[0.5, 0.8])
    figure.update_xaxes(range=[-0.4, 2.5])  # Room for the last value labels.
    return figure


def _risk_level_chart(metrics: pd.DataFrame) -> go.Figure:
    """Compare average predicted risk with the actual default rate."""

    predicted = metrics.pivot(
        index="country", columns="scenario", values="mean_predicted_probability"
    ).loc[list(COUNTRIES)]
    actual = metrics.groupby("country")["test_default_rate"].first()[list(COUNTRIES)]
    figure = go.Figure()
    for label, values, color in (
        ("Actual default rate", actual, "#94a3b8"),
        (f"Predicted: {SCENARIOS['home_country'].lower()}", predicted["home_country"], BLUE),
        (f"Predicted: {SCENARIOS['unseen_country'].lower()}", predicted["unseen_country"], ORANGE),
    ):
        figure.add_trace(
            go.Bar(
                x=list(COUNTRIES.values()),
                y=values,
                name=label,
                marker={"color": color, "cornerradius": 4},
                text=[f"{value:.0%}" for value in values],
                textposition="outside",
                textfont={"color": INK},
                cliponaxis=False,
                hovertemplate="%{x}: %{y:.1%}<extra>%{fullData.name}</extra>",
            )
        )
    figure = _style(
        figure, height=400, y_title="Borrowers defaulting", y_range=[0, 0.65]
    )
    figure.update_yaxes(tickformat=".0%")
    return figure


def _false_flag_chart(groups: pd.DataFrame, scenario: str) -> go.Figure:
    """Show the false-positive rate by credit history for one training setup."""

    table = groups[groups["scenario"] == scenario].pivot(
        index="country", columns="group", values="false_positive_rate"
    )
    figure = go.Figure()
    for group, label, color in (
        ("Has history", "Has credit history", BLUE),
        ("Thin-file", "Thin-file (new to Bondora)", ORANGE),
    ):
        values = table.loc[list(COUNTRIES), group]
        figure.add_trace(
            go.Bar(
                x=list(COUNTRIES.values()),
                y=values,
                name=label,
                marker={"color": color, "cornerradius": 4},
                text=[f"{value:.0%}" for value in values],
                textposition="outside",
                textfont={"color": INK},
                cliponaxis=False,
                hovertemplate="%{x}: %{y:.1%} wrongly flagged<extra>%{fullData.name}</extra>",
            )
        )
    figure = _style(figure, height=340, y_title="Wrongly flagged", y_range=[0, 1])
    figure.update_yaxes(tickformat=".0%")
    return figure


def _direction_chart(shap: pd.DataFrame) -> go.Figure:
    """Show whether each feature raises or lowers risk in each country."""

    home = shap[shap["scenario"] == "home_country"]
    table = home.pivot(index="feature", columns="country", values="direction")
    table = table.loc[list(FEATURES), list(COUNTRIES)]
    # Features that disagree most between countries come first.
    order = (table.max(axis=1) - table.min(axis=1)).sort_values().index
    table = table.loc[order]
    figure = go.Figure(
        go.Heatmap(
            z=table.to_numpy(),
            x=list(COUNTRIES.values()),
            y=[FEATURES[name] for name in table.index],
            zmin=-1,
            zmax=1,
            colorscale=[[0, "#7db2dc"], [0.5, "#f1f5f9"], [1, "#eba06a"]],
            xgap=2,
            ygap=2,
            text=[[f"{value:+.2f}" for value in row] for row in table.to_numpy()],
            texttemplate="%{text}",
            textfont={"color": INK},
            colorbar={
                "title": {"text": "Effect on risk"},
                "tickvals": [-1, 0, 1],
                "ticktext": ["Lowers", "None", "Raises"],
                "thickness": 12,
            },
            hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>",
        )
    )
    figure = _style(figure, height=430, y_title="", y_range=None)
    figure.update_layout(margin={"l": 240, "b": 10})
    figure.update_xaxes(side="top")
    figure.update_yaxes(showgrid=False, tickfont={"color": INK}, automargin=True)
    return figure


def _adaptation_chart(
    adaptation: pd.DataFrame, strategy: str, metric: str, y_title: str, y_range: list
) -> go.Figure:
    """Show one measure as local loans are added, with one line per country."""

    figure = go.Figure()
    for code, name in COUNTRIES.items():
        rows = adaptation[
            (adaptation["country"] == code)
            & adaptation["strategy"].isin(["transfer_only", strategy, "full_local"])
        ].sort_values("local_loans")
        labels = [
            "None" if kind == "transfer_only"
            else "All" if kind == "full_local"
            else f"{size:,}"
            for kind, size in zip(rows["strategy"], rows["local_loans"])
        ]
        figure.add_trace(
            go.Scatter(
                x=labels,
                y=rows[f"{metric}_mean"],
                name=name,
                mode="lines+markers",
                line={"color": COUNTRY_COLORS[code], "width": 2},
                marker={
                    "size": 9,
                    "symbol": COUNTRY_SYMBOLS[code],
                    "line": {"color": SURFACE, "width": 2},
                },
                customdata=rows["local_loans"],
                hovertemplate=(
                    "%{customdata:,} local loans: %{y:.3f}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    figure = _style(figure, height=360, y_title=y_title, y_range=y_range)
    figure.update_xaxes(title="Local loans available", type="category")
    figure.update_layout(hovermode="x unified")
    return figure


def _render_performance(metrics: pd.DataFrame, differences: pd.DataFrame) -> None:
    st.subheader("1. Does a model work in a country it has never seen?")
    models = list(metrics["model"].unique())
    model = st.selectbox(
        "Model",
        models,
        index=models.index("LightGBM") if "LightGBM" in models else 0,
        key="credit_cross_country_model",
    )
    chosen = metrics[metrics["model"] == model]
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Ranking borrowers by risk is weaker**")
        st.caption("ROC-AUC: 0.5 is guessing and 1.0 is perfect. The axis starts at 0.5.")
        _show_chart(_ranking_chart(chosen), "credit_cross_country_ranking")
    with right:
        st.markdown("**Predicted risk is far from reality**")
        st.caption("Average predicted risk against the actual 12-month default rate.")
        _show_chart(_risk_level_chart(chosen), "credit_cross_country_risk")

    with st.expander("All models with 95% confidence intervals"):
        table = differences[
            differences["metric"].isin(["roc_auc", "expected_calibration_error"])
        ].copy()
        table["country"] = table["country"].map(COUNTRIES)
        table["metric"] = table["metric"].map(
            {"roc_auc": "ROC-AUC", "expected_calibration_error": "Calibration error"}
        )
        table = table[
            ["country", "model", "metric", "estimate_a", "estimate_b",
             "difference_b_minus_a", "lower", "upper"]
        ].set_axis(
            ["Country", "Model", "Measure", "Same country", "Other countries",
             "Difference", "95% lower", "95% upper"],
            axis=1,
        )
        numbers = {column: "{:.3f}" for column in table.columns[3:]}
        st.dataframe(table.style.format(numbers), hide_index=True, width="stretch")
        st.caption(
            "Intervals resample individual loans. Many borrowers have several loans, "
            "so the true uncertainty is larger."
        )


def _render_fairness(groups: pd.DataFrame, gaps: pd.DataFrame) -> None:
    st.subheader("2. Are thin-file borrowers treated fairly?")
    st.caption(
        "Share of borrowers who did **not** default but were flagged as high risk "
        "(LightGBM). Lower is better, and equal bars would mean equal treatment on "
        "this measure. Thin-file means new to Bondora; credit elsewhere is unknown."
    )
    chosen = groups[
        (groups["model"] == "LightGBM")
        & (groups["attribute"] == "credit_history")
        & groups["sample_sufficient"]
    ]
    for column, scenario in zip(st.columns(2, gap="large"), SCENARIOS):
        with column:
            st.markdown(f"**{SCENARIOS[scenario]}**")
            _show_chart(
                _false_flag_chart(chosen, scenario),
                f"credit_cross_country_fairness_{scenario}",
            )
    st.markdown(
        "Thin-file borrowers are wrongly flagged more often in every case. In Spain "
        "the gap is smaller for the foreign model only because many more borrowers "
        "with a credit history are wrongly flagged too."
    )
    with st.expander("Gaps for all models, including age and gender"):
        table = gaps[gaps["metric"] == "false_positive_rate_difference"].copy()
        table["country"] = table["country"].map(COUNTRIES)
        table["scenario"] = table["scenario"].map(SCENARIOS)
        table["attribute"] = table["attribute"].map(
            {"credit_history": "Credit history", "age": "Age band", "gender": "Gender"}
        )
        table = table[
            ["country", "model", "scenario", "attribute", "estimate", "lower", "upper"]
        ].set_axis(
            ["Country", "Model", "Training data", "Group", "False-positive gap",
             "95% lower", "95% upper"],
            axis=1,
        )
        numbers = {column: "{:.3f}" for column in table.columns[4:]}
        st.dataframe(table.style.format(numbers), hide_index=True, width="stretch")
        st.caption(
            "The gap is the highest group rate minus the lowest. Gender is not shown "
            "for Spain, where it is known for under half of loans."
        )


def _render_explanation(shap: pd.DataFrame) -> None:
    st.subheader("3. Why do models fail to transfer?")
    st.markdown(
        "The same borrower feature can point in **opposite directions** in different "
        "countries. Features that disagree most are at the top."
    )
    _show_chart(_direction_chart(shap), "credit_cross_country_shap")
    st.caption(
        "Rank correlation between each feature and its SHAP value, for LightGBM models "
        "trained in each country. Positive means higher values raise predicted risk. "
        "This shows what the models learned, not what causes default."
    )


def _render_adaptation(adaptation: pd.DataFrame) -> None:
    st.subheader("4. How many local loans are needed to fix it?")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Correcting predicted risk: about 500 loans**")
        st.caption(
            "Calibration error (lower is better) after correcting the foreign model's "
            "probabilities with local loans."
        )
        _show_chart(
            _adaptation_chart(
                adaptation, "recalibrated", "expected_calibration_error",
                "Calibration error", [0, 0.35],
            ),
            "credit_cross_country_recalibration",
        )
    with right:
        st.markdown("**Ranking borrowers well: thousands of loans**")
        st.caption(
            "ROC-AUC (higher is better) after retraining on foreign and local loans "
            "together. The axis starts at 0.5."
        )
        _show_chart(
            _adaptation_chart(adaptation, "combined", "roc_auc", "ROC-AUC", [0.5, 0.8]),
            "credit_cross_country_combined",
        )
    st.caption(
        "Points from 500 to 10,000 loans average five random samples. “None” is the "
        "foreign model unchanged. “All” is a model trained only on every available "
        "local loan. Sample sizes are not evenly spaced."
    )
    with st.expander("All strategies, including the thin-file gap"):
        table = adaptation.copy()
        table["country"] = table["country"].map(COUNTRIES)
        table["strategy"] = table["strategy"].map(STRATEGIES)
        table = table[
            ["country", "strategy", "local_loans", "roc_auc_mean", "roc_auc_std",
             "expected_calibration_error_mean", "thin_file_gap_mean", "thin_file_gap_std"]
        ].set_axis(
            ["Country", "Strategy", "Local loans", "ROC-AUC", "ROC-AUC spread",
             "Calibration error", "Thin-file gap", "Thin-file gap spread"],
            axis=1,
        )
        numbers = {column: "{:.3f}" for column in table.columns[3:]}
        st.dataframe(
            table.style.format({**numbers, "Local loans": "{:,}"}, na_rep="–"),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Spread is the standard deviation over five samples. Adding local loans did "
            "not reliably reduce the thin-file gap."
        )


def render_cross_country_results() -> None:
    """Render the saved Bondora cross-country results."""

    tables, missing = _load_results()
    if missing:
        st.info("Some cross-country results have not been generated yet:")
        st.markdown("\n".join(f"- `{name}`" for name in missing))
        st.caption("The final report lists the commands that create them.")
        return

    metrics = tables["metrics"]
    loans = metrics.drop_duplicates("country")["test_loans"].sum()
    st.markdown(
        "This study uses 299,236 Bondora loans from **Estonia, Finland, and Spain** to "
        "test whether a credit model still works in a country it was not trained on. "
        f"Results come from {loans:,} held-out test loans. The dataset selector at the "
        "top of the page does not affect this tab."
    )
    st.info(
        "**Main finding:** a model from other countries should not be used unadjusted. "
        "About 500 local loans correct most of the error in predicted risk, but good "
        "ranking needs far more, and fairness has to be checked separately."
    )
    _render_performance(metrics, tables["differences"])
    _render_fairness(tables["groups"], tables["gaps"])
    _render_explanation(tables["shap"])
    _render_adaptation(tables["adaptation"])
    st.caption(
        "Limits: one lending platform, three European countries, and funded loans only. "
        "The test split is by borrower, not by time."
    )
