"""Stage 19: audit respondent coverage and provisional K=4 profile validity.

This stage is descriptive only. It joins the frozen Stage 13 K=4 assignments to
the fixed Stage 12 cohort by respondent_id and does not alter, refit, or score
the existing K-Means solution.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.pipeline_common import (
    DATASET_FILE,
    DIMENSIONS,
    PIPELINE_NAME,
    REPORT_DIR,
    SCORE_CONTRACT_VERSION,
    require_dataset,
)


STAGE = "19_cluster_coverage_profile_validity_audit"
ASSIGNMENT_FILE = REPORT_DIR / "13_kmeans_candidate_assignments.csv"
DIMENSION_MAXIMA = {dimension: len(indicators) for dimension, indicators in DIMENSIONS.items()}
DIMENSION_SCORE_COLUMNS = list(DIMENSIONS)
DIMENSION_COUNT_COLUMNS = {
    dimension: f"{dimension}__valid_indicator_count" for dimension in DIMENSIONS
}
INDICATOR_COLUMNS = {
    dimension: [f"indicator_{name}" for name in indicators]
    for dimension, indicators in DIMENSIONS.items()
}
ALL_INDICATOR_COLUMNS = [
    column for columns in INDICATOR_COLUMNS.values() for column in columns
]
TOTAL_INDICATORS = len(ALL_INDICATOR_COLUMNS)
MINIMUM_PROFILE_SUBSET_N = 30
MATERIAL_MEAN_DIFFERENCE = 0.05
BALANCED_MEAN_COVERAGE_SPREAD = 0.5
ECONOMY_CONCENTRATION_SHARE = 25.0


def _require_unique_ids(frame: pd.DataFrame, label: str) -> None:
    if "respondent_id" not in frame:
        raise ValueError(f"{label} is missing respondent_id.")
    if frame["respondent_id"].isna().any():
        raise ValueError(f"{label} contains null respondent_id values.")
    if frame["respondent_id"].duplicated().any():
        raise ValueError(f"{label} contains duplicate respondent_id values.")


def merge_k4_assignments(
    cohort: pd.DataFrame,
    assignments: pd.DataFrame,
) -> pd.DataFrame:
    """Validate frozen cohort/assignment identity and return a one-to-one join."""
    _require_unique_ids(cohort, "Feature-selected cohort")
    _require_unique_ids(assignments, "Stage 13 assignment table")
    if "k4_label" not in assignments:
        raise ValueError("Stage 13 assignment table is missing k4_label.")
    if assignments["k4_label"].isna().any():
        raise ValueError("Stage 13 K=4 assignments contain null labels.")
    if len(cohort) != len(assignments):
        raise ValueError(
            f"Cohort/assignment row-count mismatch: {len(cohort)} != {len(assignments)}."
        )

    cohort_ids = set(cohort["respondent_id"].tolist())
    assignment_ids = set(assignments["respondent_id"].tolist())
    if cohort_ids != assignment_ids:
        missing_assignments = len(cohort_ids - assignment_ids)
        missing_cohort_rows = len(assignment_ids - cohort_ids)
        raise ValueError(
            "Respondent ID merge is not exact: "
            f"{missing_assignments} cohort IDs lack assignments; "
            f"{missing_cohort_rows} assignment IDs lack cohort rows."
        )

    assignment_columns = ["respondent_id", "k4_label"]
    if "economy" in assignments:
        assignment_columns.append("economy")
    if "economycode" in assignments:
        assignment_columns.append("economycode")
    selected = assignments[assignment_columns].copy()
    rename = {column: f"assignment_{column}" for column in assignment_columns if column != "respondent_id"}
    selected = selected.rename(columns=rename)
    merged = cohort.merge(
        selected,
        on="respondent_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if len(merged) != len(cohort) or not merged["_merge"].eq("both").all():
        raise ValueError("K=4 assignment merge did not preserve every cohort respondent exactly once.")
    merged = merged.drop(columns="_merge")
    for source_column in ("economy", "economycode"):
        assignment_column = f"assignment_{source_column}"
        if assignment_column in merged:
            left = merged[source_column].astype("string")
            right = merged[assignment_column].astype("string")
            if not left.eq(right).all():
                raise ValueError(f"{source_column} differs between cohort and Stage 13 assignments.")
            merged = merged.drop(columns=assignment_column)
    merged["k4_label"] = pd.to_numeric(merged["assignment_k4_label"], errors="raise").astype(int)
    merged = merged.drop(columns="assignment_k4_label")
    if merged["k4_label"].nunique() != 4:
        raise ValueError(f"Expected four existing K=4 labels, found {merged['k4_label'].nunique()}.")
    return merged


def validate_coverage_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Check mapped indicators and the saved per-dimension coverage columns."""
    missing = sorted(set(ALL_INDICATOR_COLUMNS) - set(frame.columns))
    missing += sorted(set(DIMENSION_COUNT_COLUMNS.values()) - set(frame.columns))
    missing += sorted(set(DIMENSION_SCORE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Cohort is missing required indicator/coverage/score columns: {missing}.")
    if TOTAL_INDICATORS != 16:
        raise ValueError(f"The fixed audit expects 16 mapped indicators, found {TOTAL_INDICATORS}.")

    indicator_values = frame[ALL_INDICATOR_COLUMNS].apply(pd.to_numeric, errors="raise")
    finite_values = indicator_values.to_numpy(dtype=float)
    finite_values = finite_values[np.isfinite(finite_values)]
    if ((finite_values < 0) | (finite_values > 1)).any():
        raise ValueError("Mapped indicator values must remain within 0..1 or missing; no imputation is allowed.")
    computed_total = indicator_values.notna().sum(axis=1)
    if ((computed_total < 0) | (computed_total > TOTAL_INDICATORS)).any():
        raise ValueError("Respondent-level valid indicator count is outside 0..16.")

    for dimension, count_column in DIMENSION_COUNT_COLUMNS.items():
        maximum = DIMENSION_MAXIMA[dimension]
        observed = pd.to_numeric(frame[count_column], errors="raise")
        computed = indicator_values[INDICATOR_COLUMNS[dimension]].notna().sum(axis=1)
        if observed.isna().any() or not observed.between(0, maximum).all():
            raise ValueError(f"{count_column} is outside the valid range 0..{maximum}.")
        if not np.array_equal(observed.to_numpy(dtype=int), computed.to_numpy(dtype=int)):
            raise ValueError(f"{count_column} disagrees with the individual mapped indicator columns.")

    frame = frame.copy()
    frame["total_valid_indicator_count"] = computed_total.astype(int)
    frame["valid_indicator_pct"] = frame["total_valid_indicator_count"] / TOTAL_INDICATORS * 100.0
    frame["all_16_indicators_valid"] = frame["total_valid_indicator_count"].eq(TOTAL_INDICATORS)
    return frame


def _cluster_dimension_tables(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries: list[dict[str, Any]] = []
    distributions: list[dict[str, Any]] = []
    for cluster_id, cluster in frame.groupby("k4_label", sort=True):
        for dimension, count_column in DIMENSION_COUNT_COLUMNS.items():
            counts = cluster[count_column].astype(int)
            maximum = DIMENSION_MAXIMA[dimension]
            respondent_n = len(cluster)
            summaries.append(
                {
                    "k4_label": int(cluster_id),
                    "dimension": dimension,
                    "respondent_count": respondent_n,
                    "mean_valid_indicator_count": float(counts.mean()),
                    "median_valid_indicator_count": float(counts.median()),
                    "minimum_valid_indicator_count": int(counts.min()),
                    "maximum_valid_indicator_count": int(counts.max()),
                    "dimension_maximum": maximum,
                    "pct_maximum_dimension_coverage": float(counts.eq(maximum).mean() * 100.0),
                    "pct_only_one_valid_indicator": float(counts.eq(1).mean() * 100.0),
                }
            )
            distribution = counts.value_counts().reindex(range(maximum + 1), fill_value=0)
            for count_value, count_n in distribution.items():
                distributions.append(
                    {
                        "k4_label": int(cluster_id),
                        "dimension": dimension,
                        "valid_indicator_count": int(count_value),
                        "respondent_count": int(count_n),
                        "pct_within_cluster": float(count_n / respondent_n * 100.0),
                    }
                )
    return pd.DataFrame(summaries), pd.DataFrame(distributions)


def _economy_tables(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    contributions = (
        frame.groupby(["k4_label", "economy"], dropna=False)
        .size()
        .rename("respondent_count")
        .reset_index()
    )
    totals = frame.groupby("k4_label").size().rename("cluster_respondent_count")
    contributions = contributions.join(totals, on="k4_label")
    contributions["pct_of_cluster"] = (
        contributions["respondent_count"] / contributions["cluster_respondent_count"] * 100.0
    )
    contributions = contributions.sort_values(
        ["k4_label", "respondent_count", "economy"], ascending=[True, False, True]
    ).reset_index(drop=True)
    top_five = contributions.groupby("k4_label", group_keys=False).head(5).copy()

    summaries = []
    for cluster_id, group in contributions.groupby("k4_label", sort=True):
        top = group.head(5)
        summaries.append(
            {
                "k4_label": int(cluster_id),
                "represented_economy_count": int(group["economy"].nunique(dropna=True)),
                "respondent_count": int(group["respondent_count"].sum()),
                "largest_economy": str(group.iloc[0]["economy"]),
                "largest_economy_respondent_count": int(group.iloc[0]["respondent_count"]),
                "largest_economy_share_pct": float(group.iloc[0]["pct_of_cluster"]),
                "top_five_economies_json": json.dumps(
                    [
                        {
                            "economy": str(row.economy),
                            "respondent_count": int(row.respondent_count),
                            "pct_of_cluster": float(row.pct_of_cluster),
                        }
                        for row in top.itertuples(index=False)
                    ],
                    ensure_ascii=False,
                ),
            }
        )
    return contributions, pd.DataFrame(summaries), top_five


def _adjusted_means(frame: pd.DataFrame) -> pd.DataFrame:
    count_columns = list(DIMENSION_COUNT_COLUMNS.values())
    coverage_masks = {
        "complete_16_indicators": frame["all_16_indicators_valid"],
        "at_least_2_valid_indicators_each_dimension": frame[count_columns].ge(2).all(axis=1),
    }
    rows: list[dict[str, Any]] = []
    for cluster_id, cluster in frame.groupby("k4_label", sort=True):
        original_means = cluster[DIMENSION_SCORE_COLUMNS].mean()
        for subset_name, global_mask in coverage_masks.items():
            subset = cluster.loc[global_mask.loc[cluster.index]]
            subset_n = len(subset)
            usable = subset_n >= MINIMUM_PROFILE_SUBSET_N
            for dimension in DIMENSION_SCORE_COLUMNS:
                original_mean = float(original_means[dimension])
                adjusted_mean = float(subset[dimension].mean()) if usable else None
                difference = adjusted_mean - original_mean if adjusted_mean is not None else None
                rows.append(
                    {
                        "k4_label": int(cluster_id),
                        "dimension": dimension,
                        "comparison_subset": subset_name,
                        "subset_n": int(subset_n),
                        "cluster_n": int(len(cluster)),
                        "subset_pct_of_cluster": float(subset_n / len(cluster) * 100.0),
                        "minimum_n_for_comparison": MINIMUM_PROFILE_SUBSET_N,
                        "comparison_status": "USABLE_DESCRIPTIVE_SUBSET" if usable else "TOO_SMALL_LT_30",
                        "original_k4_mean": original_mean,
                        "coverage_adjusted_mean": adjusted_mean,
                        "difference_adjusted_minus_original": difference,
                        "absolute_difference": abs(difference) if difference is not None else None,
                        "material_difference_abs_ge_0_05": (
                            abs(difference) >= MATERIAL_MEAN_DIFFERENCE if difference is not None else None
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _validation_summary(
    frame: pd.DataFrame,
    cluster_dimension: pd.DataFrame,
    cluster_full: pd.DataFrame,
    economy_summary: pd.DataFrame,
    adjusted: pd.DataFrame,
) -> dict[str, Any]:
    mean_spreads: dict[str, float] = {}
    for dimension in DIMENSION_SCORE_COLUMNS:
        values = cluster_dimension.loc[
            cluster_dimension["dimension"].eq(dimension), "mean_valid_indicator_count"
        ]
        mean_spreads[dimension] = float(values.max() - values.min())
    maximum_spread = max(mean_spreads.values()) if mean_spreads else 0.0

    one_indicator = cluster_dimension.loc[
        cluster_dimension["pct_only_one_valid_indicator"].idxmax()
    ]
    largest_economy = economy_summary.loc[economy_summary["largest_economy_share_pct"].idxmax()]
    usable_adjusted = adjusted.loc[adjusted["comparison_status"].eq("USABLE_DESCRIPTIVE_SUBSET")]
    material_rows = usable_adjusted.loc[usable_adjusted["material_difference_abs_ge_0_05"].eq(True)]
    max_adjusted_difference = (
        float(usable_adjusted["absolute_difference"].max()) if not usable_adjusted.empty else None
    )
    material_by_subset = {
        str(subset_name): {
            "usable_cluster_dimension_comparisons": int(len(group)),
            "material_difference_comparisons": int(
                group["material_difference_abs_ge_0_05"].eq(True).sum()
            ),
            "maximum_absolute_difference": float(group["absolute_difference"].max()),
        }
        for subset_name, group in usable_adjusted.groupby("comparison_subset", sort=True)
    }
    too_small = int(adjusted["comparison_status"].eq("TOO_SMALL_LT_30").sum())

    one_indicator_message = (
        f"Highest one-indicator dimension-score rate is {one_indicator['pct_only_one_valid_indicator']:.2f}% "
        f"in K=4 cluster {int(one_indicator['k4_label'])}, {one_indicator['dimension']}."
    )
    concentration_message = (
        f"Largest single-economy cluster share is {largest_economy['largest_economy_share_pct']:.2f}% "
        f"({largest_economy['largest_economy']} in K=4 cluster {int(largest_economy['k4_label'])})."
    )
    if usable_adjusted.empty:
        adjustment_message = "No cluster/subset reached n=30; adjusted profile means are withheld as too small."
    else:
        subset_counts = {
            str(name): int(group["material_difference_abs_ge_0_05"].eq(True).sum())
            for name, group in usable_adjusted.groupby("comparison_subset", sort=True)
        }
        subset_detail = "; ".join(
            f"{name}: {count} material comparisons" for name, count in subset_counts.items()
        )
        adjustment_message = (
            f"Among usable subsets, {len(material_rows)} cluster-dimension comparisons have an absolute "
            f"mean difference >= {MATERIAL_MEAN_DIFFERENCE:.2f}; maximum absolute difference is "
            f"{max_adjusted_difference:.4f} ({subset_detail}). This is descriptive, not a significance test."
        )

    return {
        "stage": STAGE,
        "research_version": PIPELINE_NAME,
        "score_contract_version": SCORE_CONTRACT_VERSION,
        "provisional_primary_k": 4,
        "k5_used_for_comparison": False,
        "kmeans_refit": False,
        "mlp_refit": False,
        "shap_rerun": False,
        "input_dataset": str(DATASET_FILE),
        "assignment_file": str(ASSIGNMENT_FILE),
        "respondent_count": int(len(frame)),
        "respondent_ids_unique": bool(frame["respondent_id"].is_unique),
        "assignment_merge": "one_to_one_exact_id_match",
        "cluster_counts": {
            str(int(key)): int(value)
            for key, value in frame["k4_label"].value_counts().sort_index().items()
        },
        "all_16_valid_count": int(frame["all_16_indicators_valid"].sum()),
        "all_16_valid_pct": float(frame["all_16_indicators_valid"].mean() * 100.0),
        "coverage_balance": {
            "mean_valid_count_spread_by_dimension": mean_spreads,
            "largest_spread_indicators": maximum_spread,
            "descriptor_threshold_indicators": BALANCED_MEAN_COVERAGE_SPREAD,
            "balanced_by_descriptive_threshold": bool(maximum_spread <= BALANCED_MEAN_COVERAGE_SPREAD),
            "note": "Balance flag compares between-cluster mean valid-count spreads only; it is descriptive.",
        },
        "single_indicator_dimension_reliance": {
            "highest_rate_cluster": int(one_indicator["k4_label"]),
            "highest_rate_dimension": str(one_indicator["dimension"]),
            "highest_rate_pct": float(one_indicator["pct_only_one_valid_indicator"]),
            "summary": one_indicator_message,
        },
        "economy_concentration": {
            "largest_economy_share_pct": float(largest_economy["largest_economy_share_pct"]),
            "largest_economy": str(largest_economy["largest_economy"]),
            "cluster": int(largest_economy["k4_label"]),
            "descriptive_concentration_threshold_pct": ECONOMY_CONCENTRATION_SHARE,
            "concern_flag": bool(largest_economy["largest_economy_share_pct"] >= ECONOMY_CONCENTRATION_SHARE),
            "summary": concentration_message,
        },
        "coverage_adjusted_comparison": {
            "minimum_subset_n": MINIMUM_PROFILE_SUBSET_N,
            "too_small_cluster_dimension_rows": too_small,
            "material_mean_difference_threshold": MATERIAL_MEAN_DIFFERENCE,
            "by_subset": material_by_subset,
            "summary": adjustment_message,
        },
        "cluster_full_feature_coverage": cluster_full.to_dict(orient="records"),
        "limitations": [
            "The 44,116 respondents are a cohort selected by at least one mapped indicator in each dimension; this audit does not establish population representativeness.",
            "A valid-indicator count measures observed mapped answers, not measurement quality or construct validity.",
            "Missing, unanswered, refused, and not-asked inputs remain missing in the coverage counts and are not interpreted as negative responses.",
            "K=4 labels are provisional Stage 13 assignments; this stage did not refit K-Means or validate customer profiles.",
            "Coverage-adjusted comparisons are descriptive and use a declared n>=30 audit threshold and absolute mean difference >=0.05 descriptor; neither is an inferential test.",
        ],
    }


def build_audit_tables(cohort: pd.DataFrame, assignments: pd.DataFrame) -> dict[str, pd.DataFrame | dict[str, Any]]:
    merged = merge_k4_assignments(cohort, assignments)
    merged = validate_coverage_columns(merged)
    if "economy" not in merged:
        raise ValueError("The feature-selected cohort is missing economy.")

    respondent_columns = [
        "respondent_id", "economy", "k4_label", "total_valid_indicator_count",
        "valid_indicator_pct", "all_16_indicators_valid",
        *DIMENSION_COUNT_COLUMNS.values(),
    ]
    respondent_coverage = merged[respondent_columns].copy()
    all_16 = respondent_coverage.loc[respondent_coverage["all_16_indicators_valid"]].copy()
    total_distribution = (
        merged["total_valid_indicator_count"].value_counts().reindex(range(TOTAL_INDICATORS + 1), fill_value=0)
    )
    total_distribution = pd.DataFrame(
        {
            "total_valid_indicator_count": total_distribution.index.astype(int),
            "respondent_count": total_distribution.values.astype(int),
        }
    )
    total_distribution["pct_of_cohort"] = total_distribution["respondent_count"] / len(merged) * 100.0

    dimension_summary, dimension_distribution = _cluster_dimension_tables(merged)
    cluster_full = (
        merged.groupby("k4_label", sort=True)
        .agg(
            respondent_count=("respondent_id", "size"),
            respondents_all_16=("all_16_indicators_valid", "sum"),
            mean_total_valid_indicators=("total_valid_indicator_count", "mean"),
            median_total_valid_indicators=("total_valid_indicator_count", "median"),
        )
        .reset_index()
    )
    cluster_full["pct_all_16_valid"] = cluster_full["respondents_all_16"] / cluster_full["respondent_count"] * 100.0
    economy_contributions, economy_summary, economy_top_five = _economy_tables(merged)
    adjusted = _adjusted_means(merged)
    summary = _validation_summary(merged, dimension_summary, cluster_full, economy_summary, adjusted)
    return {
        "respondent_coverage": respondent_coverage,
        "respondents_all_16": all_16,
        "total_valid_distribution": total_distribution,
        "cluster_dimension_summary": dimension_summary,
        "cluster_dimension_distribution": dimension_distribution,
        "cluster_full_coverage": cluster_full,
        "cluster_economy_contributions": economy_contributions,
        "cluster_economy_summary": economy_summary,
        "cluster_economy_top_five": economy_top_five,
        "coverage_adjusted_means": adjusted,
        "validation_summary": summary,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def _write_report(summary: dict[str, Any]) -> None:
    balance = summary["coverage_balance"]
    reliance = summary["single_indicator_dimension_reliance"]
    concentration = summary["economy_concentration"]
    adjusted = summary["coverage_adjusted_comparison"]
    cluster_lines = [
        f"| {row['k4_label']} | {row['respondent_count']:,} | {row['respondents_all_16']:,} | "
        f"{row['pct_all_16_valid']:.2f}% | {row['mean_total_valid_indicators']:.2f} | "
        f"{row['median_total_valid_indicators']:.0f} |"
        for row in summary["cluster_full_feature_coverage"]
    ]
    lines = [
        "# Stage 19 — Cluster Coverage and Profile Validity Audit",
        "",
        "## Scope and method",
        "",
        f"This audit uses {summary['respondent_count']:,} rows from the frozen feature-selected cohort and the existing K=4 labels from Stage 13. Labels were joined one-to-one by `respondent_id`. K=4 remains provisional primary; K=5 was not used in this audit. No clustering, MLP, or SHAP model was run or refit.",
        "",
        "Dimension valid counts were checked against the 16 existing mapped `indicator_*` columns. Missing values were counted as unavailable; no values were imputed and no missing/not-asked response was interpreted as a negative answer.",
        "",
        "## Respondent coverage",
        "",
        f"- Respondents with all 16 mapped indicators valid: {summary['all_16_valid_count']:,} ({summary['all_16_valid_pct']:.2f}%).",
        "- The complete distribution of total valid counts (0–16, including zero-count bins) is in `19_total_valid_indicator_distribution.csv`.",
        "- Respondent-level totals, percentages and all-16 flags are in `19_respondent_coverage.csv`; full-coverage respondent IDs are in `19_respondents_all_16_indicators.csv`.",
        "",
        "## K=4 cluster full-feature coverage",
        "",
        "| K=4 label | Respondents | All 16 valid | All 16 (%) | Mean valid indicators | Median valid indicators |",
        "|---:|---:|---:|---:|---:|---:|",
        *cluster_lines,
        "",
        "## Coverage balance and one-indicator reliance",
        "",
        f"Between-cluster mean valid-count spreads by dimension: {json.dumps(balance['mean_valid_count_spread_by_dimension'], sort_keys=True)}. The largest spread is {balance['largest_spread_indicators']:.3f} indicators. Under the descriptive balance rule of at most {BALANCED_MEAN_COVERAGE_SPREAD:.1f} indicators spread, balanced = {str(balance['balanced_by_descriptive_threshold']).lower()}. This is a coverage descriptor, not a test of profile validity.",
        "",
        f"{reliance['summary']} This identifies the highest observed reliance on a single valid indicator in one dimension; it is not treated as a negative response.",
        "",
        "Full dimension-level count distributions and summary statistics are in the `19_k4_cluster_dimension_*` CSV files.",
        "",
        "## Economy representation",
        "",
        f"{concentration['summary']} The descriptive concentration threshold is {ECONOMY_CONCENTRATION_SHARE:.0f}% of a cluster. Concern flag = {str(concentration['concern_flag']).lower()}. Per-economy shares and top-five contributions are in the corresponding `19_k4_cluster_economy_*.csv` files.",
        "",
        "## Coverage-adjusted profile comparison",
        "",
        f"{adjusted['summary']} Adjusted means are reported only when a cluster-specific subset has at least {MINIMUM_PROFILE_SUBSET_N} respondents. The comparison uses the original K=4 labels and original dimension scores; it does not rescore respondents or change cluster assignments. An absolute difference of {MATERIAL_MEAN_DIFFERENCE:.2f} is a descriptive materiality marker, not a statistical threshold.",
        "",
        "## Limitations",
        "",
        *[f"- {item}" for item in summary["limitations"]],
        "",
        "This stage audits coverage and descriptive profile sensitivity only. It does not validate the cluster taxonomy, customer-level profile validity, deployment readiness, or population representativeness.",
    ]
    (REPORT_DIR / "19_cluster_coverage_profile_validity_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run_audit() -> dict[str, Any]:
    cohort = require_dataset()
    if len(cohort) != 44_116:
        raise ValueError(f"Frozen Stage 12 cohort must remain 44,116 rows; found {len(cohort)}.")
    if not ASSIGNMENT_FILE.is_file():
        raise FileNotFoundError(f"Existing Stage 13 assignment file is missing: {ASSIGNMENT_FILE}")
    assignments = pd.read_csv(ASSIGNMENT_FILE, low_memory=False)
    tables = build_audit_tables(cohort, assignments)
    outputs = {
        "respondent_coverage": "19_respondent_coverage.csv",
        "respondents_all_16": "19_respondents_all_16_indicators.csv",
        "total_valid_distribution": "19_total_valid_indicator_distribution.csv",
        "cluster_dimension_summary": "19_k4_cluster_dimension_coverage_summary.csv",
        "cluster_dimension_distribution": "19_k4_cluster_dimension_count_distribution.csv",
        "cluster_full_coverage": "19_k4_cluster_full_feature_coverage.csv",
        "cluster_economy_contributions": "19_k4_cluster_economy_contributions.csv",
        "cluster_economy_summary": "19_k4_cluster_economy_summary.csv",
        "cluster_economy_top_five": "19_k4_cluster_top_five_economy_contributions.csv",
        "coverage_adjusted_means": "19_coverage_adjusted_dimension_means.csv",
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for key, filename in outputs.items():
        table = tables[key]
        assert isinstance(table, pd.DataFrame)
        table.to_csv(REPORT_DIR / filename, index=False, encoding="utf-8-sig")
    summary = tables["validation_summary"]
    assert isinstance(summary, dict)
    (REPORT_DIR / "19_cluster_coverage_profile_validity_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_report(summary)
    return summary


def main() -> None:
    summary = run_audit()
    print(
        json.dumps(
            {
                "stage": STAGE,
                "respondents": summary["respondent_count"],
                "all_16_valid": summary["all_16_valid_count"],
                "coverage_balance": summary["coverage_balance"],
                "economy_concentration": summary["economy_concentration"],
                "coverage_adjusted_comparison": summary["coverage_adjusted_comparison"],
                "report_directory": str(REPORT_DIR),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
