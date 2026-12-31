
from pathlib import Path
import json
import hashlib
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT
    / "data"
    / "financial_inclusion"
    / "raw"
    / "findex_microdata_2025_labelled_update112425.csv"
)

OUT = (
    ROOT
    / "data"
    / "financial_inclusion"
    / "processed"
)

REPORT = (
    ROOT
    / "outputs"
    / "financial_inclusion"
    / "reports"
    / "24_component02_dataset_finalization"
)

OUT.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)


# Codebook-reviewed substantive and special response domains.
DOMAINS = {
    "con1": {"valid": [1, 2], "special": [3, 4]},
    "internet_use": {"valid": [0, 1], "special": []},
    "con9": {"valid": [1, 2], "special": [8, 9]},
    "con12": {"valid": [1, 2, 3, 4, 7], "special": [8, 9]},

    "account": {"valid": [0, 1], "special": []},
    "account_mob": {"valid": [0, 1], "special": []},
    "fin2": {"valid": [1, 2], "special": [3, 4]},

    "anydigpayment": {"valid": [0, 1], "special": []},
    "pay_utilities": {"valid": [1, 2, 3, 4], "special": [5]},
    "receive_wages": {"valid": [1, 2, 3, 4], "special": [5]},
    "receive_transfers": {"valid": [1, 2, 3, 4], "special": [5]},
    "domestic_remittances": {"valid": [1, 2, 3], "special": [4]},

    "con18": {"valid": [1, 2], "special": [8, 9]},
    "con19": {"valid": [1, 2], "special": [8, 9]},
    "con21": {"valid": [1, 2], "special": [8, 9]},
    "con23": {"valid": [1, 2], "special": [8, 9]},

    "saved": {"valid": [0, 1], "special": []},
    "fin24a": {"valid": [1, 2, 3], "special": [4, 5]},
    "fin24b": {"valid": [1, 2, 3, 4], "special": [5, 6]},
}


DIMENSIONS = {
    "connectivity": {
        "features": ["con1", "internet_use", "con9", "con12"],
        "minimum": 2,
    },
    "financial_access": {
        "features": ["account", "account_mob", "fin2"],
        "minimum": 2,
    },
    "digital_financial_usage": {
        "features": [
            "anydigpayment",
            "pay_utilities",
            "receive_wages",
            "receive_transfers",
            "domestic_remittances",
        ],
        "minimum": 3,
    },
    "digital_safety": {
        "features": ["con18", "con19", "con21", "con23"],
        "minimum": 2,
    },
    "financial_resilience": {
        "features": ["saved", "fin24a", "fin24b"],
        "minimum": 2,
    },
}


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():

    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {SOURCE}"
        )

    df = pd.read_csv(SOURCE, low_memory=False)

    required = [
        "wpid_random",
        "economy",
        *DOMAINS.keys(),
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns missing: {missing}"
        )

    if df["wpid_random"].isna().any():
        raise ValueError("Missing respondent IDs detected.")

    if df["wpid_random"].duplicated().any():
        raise ValueError("Duplicate respondent IDs detected.")

    # Keep original selected feature values unchanged.
    output_columns = [
        "wpid_random",
        "economy",
    ]

    if "wgt" in df.columns:
        output_columns.append("wgt")

    output_columns.extend(DOMAINS.keys())

    analysis = df[output_columns].copy()

    # Derive audit flags without changing original values.
    feature_audit_rows = []

    for variable, domain in DOMAINS.items():

        substantive_flag = analysis[variable].isin(
            domain["valid"]
        )

        special_flag = analysis[variable].isin(
            domain["special"]
        )

        unexpected_flag = (
            analysis[variable].notna()
            & ~substantive_flag
            & ~special_flag
        )

        analysis[f"{variable}__substantive"] = (
            substantive_flag.astype("int8")
        )

        feature_audit_rows.append({
            "variable": variable,
            "substantive_count": int(
                substantive_flag.sum()
            ),
            "special_count": int(
                special_flag.sum()
            ),
            "missing_count": int(
                analysis[variable].isna().sum()
            ),
            "unexpected_count": int(
                unexpected_flag.sum()
            ),
        })

    # Dimension eligibility indicators.
    dimension_audit_rows = []

    for dimension, config in DIMENSIONS.items():

        features = config["features"]
        minimum = config["minimum"]

        flag_columns = [
            f"{feature}__substantive"
            for feature in features
        ]

        count_column = f"{dimension}__substantive_count"
        eligible_column = f"{dimension}__eligible"

        analysis[count_column] = (
            analysis[flag_columns].sum(axis=1)
        )

        analysis[eligible_column] = (
            analysis[count_column] >= minimum
        ).astype("int8")

        dimension_audit_rows.append({
            "dimension": dimension,
            "feature_count": len(features),
            "minimum_required": minimum,
            "eligible_respondents": int(
                analysis[eligible_column].sum()
            ),
            "eligible_percent": round(
                analysis[eligible_column].mean() * 100,
                4
            ),
        })

    eligible_columns = [
        f"{dimension}__eligible"
        for dimension in DIMENSIONS
    ]

    analysis["eligible_dimension_count"] = (
        analysis[eligible_columns].sum(axis=1)
    )

    analysis["eligible_all_five_dimensions"] = (
        analysis["eligible_dimension_count"] == 5
    ).astype("int8")

    analysis["eligible_at_least_four_dimensions"] = (
        analysis["eligible_dimension_count"] >= 4
    ).astype("int8")

    analysis["eligible_at_least_three_dimensions"] = (
        analysis["eligible_dimension_count"] >= 3
    ).astype("int8")

    # Validation against reviewed Stage 2O-R and Stage 2O-S counts.
    expected = {
        "respondents": 144090,
        "economies": 140,
        "connectivity": 143988,
        "financial_access": 143609,
        "digital_financial_usage": 91839,
        "digital_safety": 64606,
        "financial_resilience": 99339,
        "all_five": 62919,
        "at_least_four": 90164,
        "at_least_three": 102527,
    }

    actual = {
        "respondents": int(len(analysis)),
        "economies": int(analysis["economy"].nunique()),
        "connectivity": int(
            analysis["connectivity__eligible"].sum()
        ),
        "financial_access": int(
            analysis["financial_access__eligible"].sum()
        ),
        "digital_financial_usage": int(
            analysis["digital_financial_usage__eligible"].sum()
        ),
        "digital_safety": int(
            analysis["digital_safety__eligible"].sum()
        ),
        "financial_resilience": int(
            analysis["financial_resilience__eligible"].sum()
        ),
        "all_five": int(
            analysis["eligible_all_five_dimensions"].sum()
        ),
        "at_least_four": int(
            analysis["eligible_at_least_four_dimensions"].sum()
        ),
        "at_least_three": int(
            analysis["eligible_at_least_three_dimensions"].sum()
        ),
    }

    mismatches = {
        key: {
            "expected": expected[key],
            "actual": actual[key],
        }
        for key in expected
        if expected[key] != actual[key]
    }

    if mismatches:
        raise ValueError(
            "Finalization validation failed: "
            + json.dumps(mismatches, indent=2)
        )

    # Output dataset: all respondents retained.
    output_file = (
        OUT / "fi_component02_analysis_base.csv"
    )

    analysis.to_csv(output_file, index=False)

    # Feature and dimension audit reports.
    pd.DataFrame(feature_audit_rows).to_csv(
        REPORT / "250_final_feature_response_audit.csv",
        index=False
    )

    pd.DataFrame(dimension_audit_rows).to_csv(
        REPORT / "251_final_dimension_eligibility.csv",
        index=False
    )

    # Economy coverage report.
    economy_coverage = (
        analysis.groupby("economy")
        .agg(
            respondents=("wpid_random", "size"),
            all_five_eligible=(
                "eligible_all_five_dimensions", "sum"
            ),
            at_least_four_eligible=(
                "eligible_at_least_four_dimensions", "sum"
            ),
            at_least_three_eligible=(
                "eligible_at_least_three_dimensions", "sum"
            ),
        )
        .reset_index()
    )

    economy_coverage.to_csv(
        REPORT / "252_final_economy_cohort_coverage.csv",
        index=False
    )

    summary = {
        "stage": "2O-T",
        "dataset_file": str(output_file),
        "source_file": str(SOURCE),
        "source_sha256": sha256_file(SOURCE),
        "output_sha256": sha256_file(output_file),
        "respondents": actual["respondents"],
        "economies": actual["economies"],
        "selected_features": len(DOMAINS),
        "dimensions": len(DIMENSIONS),
        "dimension_eligibility": {
            key: actual[key]
            for key in [
                "connectivity",
                "financial_access",
                "digital_financial_usage",
                "digital_safety",
                "financial_resilience",
            ]
        },
        "all_five_eligible": actual["all_five"],
        "at_least_four_eligible": actual["at_least_four"],
        "at_least_three_eligible": actual["at_least_three"],
        "respondents_removed": False,
        "original_response_values_preserved": True,
        "missing_values_imputed": False,
        "special_codes_recoded": False,
        "dimension_scores_calculated": False,
        "features_scaled": False,
        "model_training_performed": False,
        "baseline_5D_k5_modified": False,
        "status": "VALIDATION_PASSED_PENDING_METHOD_APPROVAL",
    }

    with open(
        REPORT / "253_stage2o_t_finalization_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nSTAGE 2O-T COMPLETED")
    print(json.dumps(summary, indent=4))
    print(f"\nAnalysis dataset: {output_file}")
    print(f"Reports: {REPORT}")


if __name__ == "__main__":
    main()
