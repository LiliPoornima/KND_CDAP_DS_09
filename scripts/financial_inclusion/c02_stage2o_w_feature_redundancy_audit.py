
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "data/financial_inclusion/processed/"
    / "fi_component02_final_5d_cohort.csv"
)

OUT = (
    ROOT / "outputs/financial_inclusion/reports/"
    / "27_feature_redundancy_audit"
)
OUT.mkdir(parents=True, exist_ok=True)


FEATURES = {
    "Connectivity": [
        "internet_use", "con9", "con12"
    ],
    "Financial Access": [
        "account", "account_mob", "fin2"
    ],
    "Digital Financial Usage": [
        "anydigpayment",
        "pay_utilities",
        "receive_wages",
        "receive_transfers",
        "domestic_remittances",
    ],
    "Digital Safety": [
        "con18", "con19", "con21", "con23"
    ],
    "Financial Resilience": [
        "saved", "fin24a", "fin24b"
    ],
}

VALID_CODES = {
    "internet_use": [0, 1],
    "con9": [1, 2],
    "con12": [1, 2, 3, 4, 7],
    "account": [0, 1],
    "account_mob": [0, 1],
    "fin2": [1, 2],
    "anydigpayment": [0, 1],
    "pay_utilities": [1, 2, 3, 4],
    "receive_wages": [1, 2, 3, 4],
    "receive_transfers": [1, 2, 3, 4],
    "domestic_remittances": [1, 2, 3],
    "con18": [1, 2],
    "con19": [1, 2],
    "con21": [1, 2],
    "con23": [1, 2],
    "saved": [0, 1],
    "fin24a": [1, 2, 3],
    "fin24b": [1, 2, 3, 4],
}


def cramers_v(x, y):
    table = pd.crosstab(x, y)

    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan

    chi2 = chi2_contingency(
        table, correction=False
    )[0]

    n = table.to_numpy().sum()
    minimum_dimension = min(
        table.shape[0] - 1,
        table.shape[1] - 1
    )

    if n == 0 or minimum_dimension == 0:
        return np.nan

    return float(
        np.sqrt(chi2 / (n * minimum_dimension))
    )


def main():

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    df = pd.read_csv(SOURCE, low_memory=False)

    if df["wpid_random"].duplicated().any():
        raise ValueError("Duplicate respondent IDs detected.")

    feature_dimension = {
        feature: dimension
        for dimension, variables in FEATURES.items()
        for feature in variables
    }

    # Remove constant variables from association analysis.
    variation_rows = []

    for feature in feature_dimension:

        if feature not in df.columns:
            raise ValueError(f"Missing feature: {feature}")

        valid = df[feature].where(
            df[feature].isin(VALID_CODES[feature])
        )

        variation_rows.append({
            "variable": feature,
            "dimension": feature_dimension[feature],
            "valid_responses": int(valid.notna().sum()),
            "unique_valid_categories": int(
                valid.nunique()
            ),
            "constant_variable": valid.nunique() <= 1,
        })

    variation = pd.DataFrame(variation_rows)

    # Pairwise Cramer's V, using valid responses only.
    association_rows = []

    variables = list(feature_dimension.keys())

    for i, first in enumerate(variables):

        for second in variables[i + 1:]:

            x = df[first].where(
                df[first].isin(VALID_CODES[first])
            )

            y = df[second].where(
                df[second].isin(VALID_CODES[second])
            )

            valid_pair = x.notna() & y.notna()

            if valid_pair.sum() == 0:
                continue

            value = cramers_v(
                x[valid_pair],
                y[valid_pair]
            )

            association_rows.append({
                "variable_1": first,
                "dimension_1": feature_dimension[first],
                "variable_2": second,
                "dimension_2": feature_dimension[second],
                "pairwise_n": int(valid_pair.sum()),
                "cramers_v": (
                    round(value, 5)
                    if pd.notna(value) else None
                ),
                "same_dimension": (
                    feature_dimension[first]
                    == feature_dimension[second]
                ),
            })

    associations = pd.DataFrame(association_rows)

    associations = associations.sort_values(
        "cramers_v",
        ascending=False,
        na_position="last"
    )

    # Focused review of theoretically overlapping variables.
    priority_pairs = {
        frozenset(["account", "account_mob"]),
        frozenset(["account", "fin2"]),
        frozenset(["account_mob", "anydigpayment"]),
        frozenset(["anydigpayment", "pay_utilities"]),
        frozenset(["anydigpayment", "receive_wages"]),
        frozenset(["anydigpayment", "receive_transfers"]),
        frozenset(["con21", "con23"]),
        frozenset(["con18", "con19"]),
        frozenset(["saved", "fin24a"]),
        frozenset(["fin24a", "fin24b"]),
    }

    associations["priority_review"] = associations.apply(
        lambda row: frozenset([
            row["variable_1"],
            row["variable_2"]
        ]) in priority_pairs,
        axis=1
    )

    priority = associations[
        associations["priority_review"]
    ].copy()

    # Within-dimension summary.
    dimension_summary = []

    for dimension in FEATURES:

        subset = associations[
            associations["dimension_1"].eq(dimension)
            & associations["dimension_2"].eq(dimension)
        ]

        values = subset["cramers_v"].dropna()

        dimension_summary.append({
            "dimension": dimension,
            "pair_count": int(len(subset)),
            "mean_cramers_v": (
                round(values.mean(), 5)
                if len(values) else None
            ),
            "maximum_cramers_v": (
                round(values.max(), 5)
                if len(values) else None
            ),
        })

    dimension_summary = pd.DataFrame(
        dimension_summary
    )

    variation.to_csv(
        OUT / "280_feature_variation_audit.csv",
        index=False
    )

    associations.to_csv(
        OUT / "281_pairwise_feature_associations.csv",
        index=False
    )

    priority.to_csv(
        OUT / "282_priority_redundancy_pairs.csv",
        index=False
    )

    dimension_summary.to_csv(
        OUT / "283_dimension_association_summary.csv",
        index=False
    )

    summary = {
        "stage": "2O-W",
        "respondents": int(len(df)),
        "economies": int(df["economy"].nunique()),
        "features_reviewed": len(variables),
        "pairwise_comparisons": int(len(associations)),
        "constant_features": variation.loc[
            variation["constant_variable"],
            "variable"
        ].tolist(),
        "scores_calculated": False,
        "recoding_performed": False,
        "imputation_performed": False,
        "model_training_performed": False,
        "feature_removal_performed": False,
        "decision_status": "PENDING_REVIEW",
    }

    with open(
        OUT / "284_stage2o_w_run_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nSTAGE 2O-W COMPLETED")
    print(json.dumps(summary, indent=4))
    print(f"\nReports saved to: {OUT}")


if __name__ == "__main__":
    main()
