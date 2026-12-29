
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "data/financial_inclusion/processed/"
    / "fi_component02_final_5d_cohort.csv"
)

OUT = ROOT / "data/financial_inclusion/processed/"

REPORT = (
    ROOT / "outputs/financial_inclusion/reports/"
    / "29_final_scoring_validation"
)
REPORT.mkdir(parents=True, exist_ok=True)

MIN_ITEMS = 2

# Scoring mappings.
BASE = {
    "internet_use": {0: 0, 1: 1},
    "con9": {1: 1, 2: 0},
    "con12": {
        1: 1, 2: 0.75, 3: 0.50,
        4: 0.25, 7: 0
    },
    "account": {0: 0, 1: 1},
    "account_mob": {0: 0, 1: 1},
    "fin2": {1: 1, 2: 0},
    "anydigpayment": {0: 0, 1: 1},
    "con18": {1: 1, 2: 0},
    "con19": {1: 1, 2: 0},
    "con21": {1: 0, 2: 1},
    "con23": {1: 0, 2: 1},
    "saved": {0: 0, 1: 1},
    "fin24a": {1: 0, 2: 0.5, 3: 1},
    "fin24b": {1: 1, 2: 2/3, 3: 1/3, 4: 0},
}

TRANSACTION_VARIABLES = [
    "pay_utilities",
    "receive_wages",
    "receive_transfers",
    "domestic_remittances",
]

DIMENSIONS = {
    "connectivity": [
        "internet_use", "con9", "con12"
    ],
    "financial_access": [
        "account", "account_mob", "fin2"
    ],
    "digital_financial_usage": [
        "anydigpayment",
        "pay_utilities",
        "receive_wages",
        "receive_transfers",
        "domestic_remittances",
    ],
    "digital_safety": [
        "con18", "con19", "con21", "con23"
    ],
    "financial_resilience": [
        "saved", "fin24a", "fin24b"
    ],
}


def make_scores(df, scenario, minimum=2):

    result = pd.DataFrame(index=df.index)

    # Standard indicators.
    for variable, mapping in BASE.items():
        result[variable] = df[variable].map(mapping)

    # Transaction indicators.
    for variable in TRANSACTION_VARIABLES:

        if variable == "domestic_remittances":
            mapping = {
                1: 1,  # Account
                2: np.nan,  # Other method
                3: 0,  # No remittance
            }
        else:
            mapping = {
                1: 1,  # Account
                2: 0,  # Cash only
                3: np.nan,  # Other method
                4: np.nan,  # No activity in Scenario A
            }

        if scenario == "activity_aware":
            if variable == "domestic_remittances":
                mapping[3] = 0
            else:
                mapping[4] = 0

        result[variable] = df[variable].map(mapping)

    dimension_counts = {}

    for dimension, features in DIMENSIONS.items():

        valid_count = result[features].notna().sum(axis=1)

        dimension_counts[dimension] = valid_count

        result[f"{dimension}__valid_count"] = valid_count

        result[f"{dimension}__score"] = (
            result[features].mean(axis=1)
            .where(valid_count >= minimum)
        )

    score_columns = [
        f"{dimension}__score"
        for dimension in DIMENSIONS
    ]

    result["scored_dimension_count"] = (
        result[score_columns].notna().sum(axis=1)
    )

    result["all_five_scores_available"] = (
        result["scored_dimension_count"] == 5
    ).astype("int8")

    return result


def main():

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    df = pd.read_csv(SOURCE, low_memory=False)

    if df["wpid_random"].isna().any():
        raise ValueError("Missing respondent IDs.")

    if df["wpid_random"].duplicated().any():
        raise ValueError("Duplicate respondent IDs.")

    # Two scoring scenarios.
    conservative = make_scores(
        df, "conservative", MIN_ITEMS
    )

    activity_aware = make_scores(
        df, "activity_aware", MIN_ITEMS
    )

    # Scenario comparison.
    comparison_rows = []

    for dimension in DIMENSIONS:

        a = conservative[f"{dimension}__score"]
        b = activity_aware[f"{dimension}__score"]

        overlap = a.notna() & b.notna()

        if overlap.sum() > 2:
            correlation = spearmanr(
                a[overlap], b[overlap]
            ).statistic
        else:
            correlation = np.nan

        comparison_rows.append({
            "dimension": dimension,
            "scenario_a_scored": int(a.notna().sum()),
            "scenario_b_scored": int(b.notna().sum()),
            "additional_scores_scenario_b": int(
                b.notna().sum() - a.notna().sum()
            ),
            "scenario_a_mean": (
                round(a.mean(), 5) if a.notna().any() else None
            ),
            "scenario_b_mean": (
                round(b.mean(), 5) if b.notna().any() else None
            ),
            "spearman_correlation_on_overlap": (
                round(correlation, 5)
                if pd.notna(correlation) else None
            ),
        })

    comparison = pd.DataFrame(comparison_rows)

    # Minimum-item sensitivity for Scenario B.
    sensitivity_rows = []

    for minimum in [2, 3]:

        candidate = make_scores(
            df, "activity_aware", minimum
        )

        for dimension in DIMENSIONS:

            scores = candidate[f"{dimension}__score"]

            sensitivity_rows.append({
                "minimum_valid_items": minimum,
                "dimension": dimension,
                "scored_respondents": int(scores.notna().sum()),
                "scored_percent": round(
                    scores.notna().mean() * 100, 4
                ),
                "mean_score": (
                    round(scores.mean(), 5)
                    if scores.notna().any() else None
                ),
            })

        sensitivity_rows.append({
            "minimum_valid_items": minimum,
            "dimension": "ALL_FIVE",
            "scored_respondents": int(
                candidate["all_five_scores_available"].sum()
            ),
            "scored_percent": round(
                candidate["all_five_scores_available"].mean() * 100,
                4
            ),
            "mean_score": None,
        })

    sensitivity = pd.DataFrame(sensitivity_rows)

    # Detailed respondent-level candidate scores.
    final_scores = activity_aware.copy()

    final_scores.insert(
        0, "wpid_random", df["wpid_random"]
    )
    final_scores.insert(
        1, "economy", df["economy"]
    )

    if "wgt" in df.columns:
        final_scores.insert(
            2, "wgt", df["wgt"]
        )

    # Keep original feature values in a separate audit copy.
    audit_output = OUT / "fi_component02_scoring_validation_candidate.csv"
    final_scores.to_csv(audit_output, index=False)

    # Candidate clustering matrix: all five scores available.
    clustering = final_scores.loc[
        final_scores["all_five_scores_available"] == 1,
        [
            "wpid_random",
            "economy",
            "connectivity__score",
            "financial_access__score",
            "digital_financial_usage__score",
            "digital_safety__score",
            "financial_resilience__score",
        ]
    ].copy()

    clustering_output = (
        OUT / "fi_component02_clustering_candidate.csv"
    )
    clustering.to_csv(clustering_output, index=False)

    comparison.to_csv(
        REPORT / "300_scoring_scenario_comparison.csv",
        index=False
    )

    sensitivity.to_csv(
        REPORT / "301_minimum_item_sensitivity.csv",
        index=False
    )

    # Economy coverage for candidate clustering matrix.
    economy = (
        clustering.groupby("economy")
        .size()
        .reset_index(name="complete_score_respondents")
        .sort_values(
            "complete_score_respondents",
            ascending=False
        )
    )

    economy.to_csv(
        REPORT / "302_clustering_candidate_economy_coverage.csv",
        index=False
    )

    summary = {
        "stage": "2O-Y",
        "input_respondents": int(len(df)),
        "input_economies": int(df["economy"].nunique()),
        "scenario_a": "Conservative transaction scoring",
        "scenario_b": "Activity-aware transaction scoring",
        "preferred_candidate": "Scenario B, pending review",
        "minimum_valid_items": MIN_ITEMS,
        "scenario_b_all_five_scores": int(
            activity_aware["all_five_scores_available"].sum()
        ),
        "scenario_b_complete_score_percent": round(
            activity_aware["all_five_scores_available"].mean() * 100,
            4
        ),
        "clustering_candidate_rows": int(len(clustering)),
        "clustering_candidate_economies": int(
            clustering["economy"].nunique()
        ),
        "scores_are_provisional": True,
        "model_training_performed": False,
        "clustering_performed": False,
        "status": "PENDING_SCORING_APPROVAL",
    }

    with open(
        REPORT / "303_stage2o_y_run_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nSTAGE 2O-Y COMPLETED")
    print(json.dumps(summary, indent=4))
    print(f"\nCandidate scoring file: {audit_output}")
    print(f"Candidate clustering file: {clustering_output}")
    print(f"Reports: {REPORT}")


if __name__ == "__main__":
    main()
