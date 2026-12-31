
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "data/financial_inclusion/processed/"
    / "fi_component02_final_5d_cohort.csv"
)

OUT = (
    ROOT / "data/financial_inclusion/processed/"
)

REPORT = (
    ROOT / "outputs/financial_inclusion/reports/"
    / "28_dimension_scoring_prototype"
)
REPORT.mkdir(parents=True, exist_ok=True)

MIN_VALID_ITEMS = 2

# Each mapping converts a valid original response into a
# provisional 0-1 item score. None means not applicable.

SCORING = {
    "internet_use": {
        0: 0.0, 1: 1.0
    },
    "con9": {
        1: 1.0, 2: 0.0
    },
    "con12": {
        1: 1.0, 2: 0.75, 3: 0.50,
        4: 0.25, 7: 0.0
    },

    "account": {
        0: 0.0, 1: 1.0
    },
    "account_mob": {
        0: 0.0, 1: 1.0
    },
    "fin2": {
        1: 1.0, 2: 0.0
    },

    "anydigpayment": {
        0: 0.0, 1: 1.0
    },
    "pay_utilities": {
        1: 1.0, 2: 0.0,
        3: None, 4: None
    },
    "receive_wages": {
        1: 1.0, 2: 0.0,
        3: None, 4: None
    },
    "receive_transfers": {
        1: 1.0, 2: 0.0,
        3: None, 4: None
    },
    "domestic_remittances": {
        1: 1.0, 2: None, 3: None
    },

    "con18": {
        1: 1.0, 2: 0.0
    },
    "con19": {
        1: 1.0, 2: 0.0
    },
    "con21": {
        1: 0.0, 2: 1.0
    },
    "con23": {
        1: 0.0, 2: 1.0
    },

    "saved": {
        0: 0.0, 1: 1.0
    },
    "fin24a": {
        1: 0.0, 2: 0.5, 3: 1.0
    },
    "fin24b": {
        1: 1.0, 2: 2/3,
        3: 1/3, 4: 0.0
    },
}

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


def main():

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    df = pd.read_csv(SOURCE, low_memory=False)

    if df["wpid_random"].isna().any():
        raise ValueError("Missing respondent IDs.")

    if df["wpid_random"].duplicated().any():
        raise ValueError("Duplicate respondent IDs.")

    result = df.copy()

    # Convert each original response into a separate score.
    for variable, mapping in SCORING.items():

        if variable not in result.columns:
            raise ValueError(
                f"Missing scoring variable: {variable}"
            )

        result[f"{variable}__score"] = (
            result[variable].map(mapping)
        )

    dimension_rows = []

    for dimension, variables in DIMENSIONS.items():

        score_columns = [
            f"{variable}__score"
            for variable in variables
        ]

        valid_count_column = (
            f"{dimension}__valid_item_count"
        )

        result[valid_count_column] = (
            result[score_columns].notna().sum(axis=1)
        )

        result[f"{dimension}__score"] = (
            result[score_columns].mean(axis=1)
            .where(
                result[valid_count_column] >= MIN_VALID_ITEMS
            )
        )

        result[f"{dimension}__score_eligible"] = (
            result[f"{dimension}__score"].notna()
        ).astype("int8")

        scores = result[f"{dimension}__score"]

        dimension_rows.append({
            "dimension": dimension,
            "features": len(variables),
            "minimum_valid_items": MIN_VALID_ITEMS,
            "scored_respondents": int(scores.notna().sum()),
            "unscored_respondents": int(scores.isna().sum()),
            "scored_percent": round(
                scores.notna().mean() * 100, 4
            ),
            "mean_score": (
                round(scores.mean(), 5)
                if scores.notna().any() else None
            ),
            "median_score": (
                round(scores.median(), 5)
                if scores.notna().any() else None
            ),
            "minimum_score": (
                round(scores.min(), 5)
                if scores.notna().any() else None
            ),
            "maximum_score": (
                round(scores.max(), 5)
                if scores.notna().any() else None
            ),
        })

    dimension_columns = [
        f"{dimension}__score"
        for dimension in DIMENSIONS
    ]

    result["scored_dimension_count"] = (
        result[dimension_columns].notna().sum(axis=1)
    )

    result["all_five_scores_available"] = (
        result["scored_dimension_count"] == 5
    ).astype("int8")

    # Respondent-level scoring coverage.
    coverage = (
        result["scored_dimension_count"]
        .value_counts()
        .sort_index()
        .rename_axis("available_dimension_count")
        .reset_index(name="respondents")
    )

    coverage["percent"] = (
        coverage["respondents"] / len(result) * 100
    ).round(4)

    # Score distribution by economy.
    economy_rows = []

    for economy, group in result.groupby("economy"):

        row = {
            "economy": economy,
            "respondents": len(group),
        }

        for dimension in DIMENSIONS:

            scores = group[f"{dimension}__score"]

            row[f"{dimension}__scored"] = int(
                scores.notna().sum()
            )

            row[f"{dimension}__mean"] = (
                round(scores.mean(), 5)
                if scores.notna().any() else None
            )

        economy_rows.append(row)

    economy_summary = pd.DataFrame(economy_rows)

    # Export prototype dataset.
    output_file = (
        OUT / "fi_component02_scoring_prototype.csv"
    )

    result.to_csv(output_file, index=False)

    pd.DataFrame(dimension_rows).to_csv(
        REPORT / "290_dimension_score_summary.csv",
        index=False
    )

    coverage.to_csv(
        REPORT / "291_respondent_scoring_coverage.csv",
        index=False
    )

    economy_summary.to_csv(
        REPORT / "292_economy_dimension_score_summary.csv",
        index=False
    )

    summary = {
        "stage": "2O-X",
        "respondents": int(len(result)),
        "economies": int(result["economy"].nunique()),
        "features_transformed": len(SCORING),
        "dimensions": len(DIMENSIONS),
        "minimum_valid_items_per_dimension": MIN_VALID_ITEMS,
        "all_five_scores_available": int(
            result["all_five_scores_available"].sum()
        ),
        "score_range": [0, 1],
        "equal_item_weighting": True,
        "original_response_columns_preserved": True,
        "raw_dataset_modified": False,
        "model_training_performed": False,
        "clustering_performed": False,
        "status": "PROTOTYPE_PENDING_VALIDATION",
    }

    with open(
        REPORT / "293_stage2o_x_run_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nSTAGE 2O-X COMPLETED")
    print(json.dumps(summary, indent=4))
    print(f"\nDataset: {output_file}")
    print(f"Reports: {REPORT}")


if __name__ == "__main__":
    main()
