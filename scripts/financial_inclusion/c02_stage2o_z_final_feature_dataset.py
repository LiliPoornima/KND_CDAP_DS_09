
from pathlib import Path
import json
import hashlib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "data/financial_inclusion/processed/"
    / "fi_component02_final_5d_cohort.csv"
)

OUT = ROOT / "data/financial_inclusion/processed/"

REPORT = (
    ROOT / "outputs/financial_inclusion/reports/"
    / "30_final_feature_dataset"
)
REPORT.mkdir(parents=True, exist_ok=True)

MIN_ITEMS = 2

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

BASE_MAPPING = {
    "internet_use": {0: 0.0, 1: 1.0},
    "con9": {1: 1.0, 2: 0.0},
    "con12": {
        1: 1.0, 2: 0.75, 3: 0.50,
        4: 0.25, 7: 0.0
    },
    "account": {0: 0.0, 1: 1.0},
    "account_mob": {0: 0.0, 1: 1.0},
    "fin2": {1: 1.0, 2: 0.0},
    "anydigpayment": {0: 0.0, 1: 1.0},
    "con18": {1: 1.0, 2: 0.0},
    "con19": {1: 1.0, 2: 0.0},
    "con21": {1: 0.0, 2: 1.0},
    "con23": {1: 0.0, 2: 1.0},
    "saved": {0: 0.0, 1: 1.0},
    "fin24a": {1: 0.0, 2: 0.5, 3: 1.0},
    "fin24b": {
        1: 1.0, 2: 2/3, 3: 1/3, 4: 0.0
    },
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()


def score_dataset(df, scenario):

    scores = pd.DataFrame(index=df.index)

    for variable, mapping in BASE_MAPPING.items():
        scores[variable] = df[variable].map(mapping)

    transaction_mappings = {
        "pay_utilities": {
            1: 1.0, 2: 0.0, 3: np.nan, 4: np.nan
        },
        "receive_wages": {
            1: 1.0, 2: 0.0, 3: np.nan, 4: np.nan
        },
        "receive_transfers": {
            1: 1.0, 2: 0.0, 3: np.nan, 4: np.nan
        },
        "domestic_remittances": {
            1: 1.0, 2: np.nan, 3: np.nan
        },
    }

    if scenario == "B":
        transaction_mappings["pay_utilities"][4] = 0.0
        transaction_mappings["receive_wages"][4] = 0.0
        transaction_mappings["receive_transfers"][4] = 0.0
        transaction_mappings["domestic_remittances"][3] = 0.0

    for variable, mapping in transaction_mappings.items():
        scores[variable] = df[variable].map(mapping)

    output = pd.DataFrame(index=df.index)

    for dimension, variables in DIMENSIONS.items():

        valid_count = scores[variables].notna().sum(axis=1)

        output[f"{dimension}__valid_items"] = valid_count

        output[f"{dimension}__score"] = (
            scores[variables].mean(axis=1)
            .where(valid_count >= MIN_ITEMS)
        )

    score_columns = [
        f"{dimension}__score"
        for dimension in DIMENSIONS
    ]

    output["scored_dimension_count"] = (
        output[score_columns].notna().sum(axis=1)
    )

    output["all_five_scores_available"] = (
        output["scored_dimension_count"] == 5
    ).astype("int8")

    return output


def main():

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    df = pd.read_csv(SOURCE, low_memory=False)

    if df["wpid_random"].isna().any():
        raise ValueError("Missing respondent IDs.")

    if df["wpid_random"].duplicated().any():
        raise ValueError("Duplicate respondent IDs.")

    if df["economy"].isna().any():
        raise ValueError("Missing economy values.")

    required = set(BASE_MAPPING) | {
        "pay_utilities",
        "receive_wages",
        "receive_transfers",
        "domestic_remittances",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")

    # Scenario A is primary. Scenario B is sensitivity only.
    primary = score_dataset(df, "A")
    sensitivity = score_dataset(df, "B")

    metadata_columns = ["wpid_random", "economy"]

    if "wgt" in df.columns:
        metadata_columns.append("wgt")

    final_features = pd.concat(
        [
            df[metadata_columns].reset_index(drop=True),
            primary.reset_index(drop=True),
        ],
        axis=1,
    )

    scenario_b = pd.concat(
        [
            df[metadata_columns].reset_index(drop=True),
            sensitivity.reset_index(drop=True),
        ],
        axis=1,
    )

    # Primary complete five-dimensional clustering matrix.
    score_columns = [
        f"{dimension}__score"
        for dimension in DIMENSIONS
    ]

    complete_mask = (
        final_features["all_five_scores_available"] == 1
    )

    clustering = final_features.loc[
        complete_mask,
        ["wpid_random", "economy"] + score_columns
    ].copy()

    if clustering[score_columns].isna().any().any():
        raise ValueError("Missing scores in clustering matrix.")

    if not clustering[score_columns].apply(
        lambda column: column.between(0, 1).all()
    ).all():
        raise ValueError("Score outside 0-1 range.")

    # Save datasets.
    files = {
        "final_features": (
            OUT / "fi_component02_final_features.csv",
            final_features,
        ),
        "clustering_matrix": (
            OUT / "fi_component02_final_clustering_matrix.csv",
            clustering,
        ),
        "scenario_b": (
            OUT / "fi_component02_scenario_b_sensitivity.csv",
            scenario_b,
        ),
    }

    for path, data in files.values():
        data.to_csv(path, index=False)

    # Dimension summary.
    summary_rows = []

    for dimension in DIMENSIONS:

        column = f"{dimension}__score"
        values = final_features[column]

        summary_rows.append({
            "dimension": dimension,
            "scored_respondents": int(values.notna().sum()),
            "missing_scores": int(values.isna().sum()),
            "coverage_percent": round(
                values.notna().mean() * 100, 4
            ),
            "mean_score": round(values.mean(), 5),
            "median_score": round(values.median(), 5),
        })

    pd.DataFrame(summary_rows).to_csv(
        REPORT / "310_final_dimension_score_summary.csv",
        index=False,
    )

    economy_summary = (
        clustering.groupby("economy")
        .size()
        .reset_index(name="clustering_respondents")
        .sort_values(
            "clustering_respondents",
            ascending=False,
        )
    )

    economy_summary.to_csv(
        REPORT / "311_final_clustering_economy_coverage.csv",
        index=False,
    )

    summary = {
        "stage": "2O-Z",
        "primary_scoring_scenario": "A - conservative",
        "sensitivity_scenario": "B - activity-aware",
        "input_respondents": int(len(df)),
        "input_economies": int(df["economy"].nunique()),
        "final_feature_rows": int(len(final_features)),
        "final_clustering_rows": int(len(clustering)),
        "clustering_economies": int(
            clustering["economy"].nunique()
        ),
        "dimension_scores": 5,
        "minimum_valid_items": MIN_ITEMS,
        "score_range": [0, 1],
        "survey_weight_in_clustering_features": False,
        "original_response_columns_modified": False,
        "model_training_performed": False,
        "clustering_performed": False,
        "status": "FINAL_FEATURES_CREATED_PENDING_APPROVAL",
        "files": {
            name: str(path)
            for name, (path, _) in files.items()
        },
    }

    summary["final_features_sha256"] = sha256_file(
        files["final_features"][0]
    )
    summary["clustering_matrix_sha256"] = sha256_file(
        files["clustering_matrix"][0]
    )

    with open(
        REPORT / "312_stage2o_z_finalization_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nSTAGE 2O-Z COMPLETED")
    print(json.dumps(summary, indent=4))
    print(f"\nReports: {REPORT}")


if __name__ == "__main__":
    main()
