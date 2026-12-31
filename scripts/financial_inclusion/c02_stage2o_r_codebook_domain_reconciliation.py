from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT
    / "data/financial_inclusion/raw/"
    / "findex_microdata_2025_labelled_update112425.csv"
)

OUT = (
    ROOT
    / "outputs/financial_inclusion/reports/"
    / "22_codebook_domain_reconciliation"
)
OUT.mkdir(parents=True, exist_ok=True)

# Substantive codes and documented special codes.
# These domains follow the reviewed 2025 codebook definitions.

DOMAINS = {
    "con1": {
        "substantive": [1, 2],
        "special": [3, 4],
    },
    "internet_use": {
        "substantive": [0, 1],
        "special": [],
    },
    "con9": {
        "substantive": [1, 2],
        "special": [8, 9],
    },
    "con12": {
        "substantive": [1, 2, 3, 4, 7],
        "special": [8, 9],
    },
    "account": {
        "substantive": [0, 1],
        "special": [],
    },
    "account_mob": {
        "substantive": [0, 1],
        "special": [],
    },
    "fin2": {
        "substantive": [1, 2],
        "special": [3, 4],
    },
    "anydigpayment": {
        "substantive": [0, 1],
        "special": [],
    },
    "pay_utilities": {
        "substantive": [1, 2, 3, 4],
        "special": [5],
    },
    "receive_wages": {
        "substantive": [1, 2, 3, 4],
        "special": [5],
    },
    "receive_transfers": {
        "substantive": [1, 2, 3, 4],
        "special": [5],
    },
    "domestic_remittances": {
        "substantive": [1, 2, 3],
        "special": [4],
    },
    "con18": {
        "substantive": [1, 2],
        "special": [8, 9],
    },
    "con19": {
        "substantive": [1, 2],
        "special": [8, 9],
    },
    "con21": {
        "substantive": [1, 2],
        "special": [8, 9],
    },
    "con23": {
        "substantive": [1, 2],
        "special": [8, 9],
    },
    "saved": {
        "substantive": [0, 1],
        "special": [],
    },
    "fin24a": {
        "substantive": [1, 2, 3],
        "special": [4, 5],
    },
    "fin24b": {
        "substantive": [1, 2, 3, 4],
        "special": [5, 6],
    },
}

DIMENSIONS = {
    "Connectivity": {
        "features": ["con1", "internet_use", "con9", "con12"],
        "minimum": 2,
    },
    "Financial Access": {
        "features": ["account", "account_mob", "fin2"],
        "minimum": 2,
    },
    "Digital Financial Usage": {
        "features": [
            "anydigpayment",
            "pay_utilities",
            "receive_wages",
            "receive_transfers",
            "domestic_remittances",
        ],
        "minimum": 3,
    },
    "Digital Safety": {
        "features": ["con18", "con19", "con21", "con23"],
        "minimum": 2,
    },
    "Financial Resilience": {
        "features": ["saved", "fin24a", "fin24b"],
        "minimum": 2,
    },
}


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Dataset not found: {SOURCE}")

    df = pd.read_csv(SOURCE, low_memory=False)

    required = list(DOMAINS.keys())
    missing_columns = [c for c in required if c not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    feature_rows = []
    code_rows = []
    substantive_flags = {}

    for variable, domain in DOMAINS.items():
        series = df[variable]

        substantive = series.isin(domain["substantive"])
        special = series.isin(domain["special"])
        missing = series.isna()
        unexpected = ~(substantive | special | missing)

        substantive_flags[variable] = substantive

        feature_rows.append({
            "variable": variable,
            "substantive_count": int(substantive.sum()),
            "special_code_count": int(special.sum()),
            "unexpected_code_count": int(unexpected.sum()),
            "missing_count": int(missing.sum()),
            "substantive_percent": round(
                substantive.mean() * 100, 4
            ),
            "special_code_percent": round(
                special.mean() * 100, 4
            ),
            "unexpected_code_percent": round(
                unexpected.mean() * 100, 4
            ),
            "missing_percent": round(
                missing.mean() * 100, 4
            ),
            "substantive_codes": ",".join(
                map(str, domain["substantive"])
            ),
            "documented_special_codes": ",".join(
                map(str, domain["special"])
            ),
        })

        counts = series.value_counts(dropna=False)

        for code, count in counts.items():
            if pd.isna(code):
                classification = "Missing"
            elif code in domain["substantive"]:
                classification = "Substantive"
            elif code in domain["special"]:
                classification = "Documented special"
            else:
                classification = "Unexpected"

            code_rows.append({
                "variable": variable,
                "observed_code": (
                    "MISSING" if pd.isna(code) else code
                ),
                "count": int(count),
                "classification": classification,
            })

    feature_audit = pd.DataFrame(feature_rows)
    code_audit = pd.DataFrame(code_rows)

    # Recalculate dimension eligibility using substantive responses only.
    dimension_rows = []
    respondent_flags = {}

    for dimension, config in DIMENSIONS.items():
        features = config["features"]
        minimum = config["minimum"]

        valid_count = pd.DataFrame({
            feature: substantive_flags[feature]
            for feature in features
        }).sum(axis=1)

        eligible = valid_count >= minimum
        respondent_flags[dimension] = eligible

        dimension_rows.append({
            "dimension": dimension,
            "feature_count": len(features),
            "minimum_substantive_features": minimum,
            "eligible_respondents": int(eligible.sum()),
            "eligible_percent": round(
                eligible.mean() * 100, 4
            ),
            "ineligible_respondents": int((~eligible).sum()),
        })

    dimension_audit = pd.DataFrame(dimension_rows)

    respondent_dimensions = pd.DataFrame(respondent_flags)
    respondent_dimensions["eligible_dimensions_count"] = (
        respondent_dimensions.sum(axis=1)
    )

    respondent_dimensions["eligible_all_five"] = (
        respondent_dimensions["eligible_dimensions_count"] == 5
    )
    respondent_dimensions["eligible_at_least_four"] = (
        respondent_dimensions["eligible_dimensions_count"] >= 4
    )
    respondent_dimensions["eligible_at_least_three"] = (
        respondent_dimensions["eligible_dimensions_count"] >= 3
    )

    cohort_summary = {
        "stage": "2O-R",
        "respondents": int(len(df)),
        "economies": int(df["economy"].nunique()),
        "features": len(DOMAINS),
        "dimensions": len(DIMENSIONS),
        "all_five_eligible": int(
            respondent_dimensions["eligible_all_five"].sum()
        ),
        "at_least_four_eligible": int(
            respondent_dimensions["eligible_at_least_four"].sum()
        ),
        "at_least_three_eligible": int(
            respondent_dimensions["eligible_at_least_three"].sum()
        ),
        "unexpected_code_cells": int(
            feature_audit["unexpected_code_count"].sum()
        ),
        "special_code_cells": int(
            feature_audit["special_code_count"].sum()
        ),
        "scores_calculated": False,
        "recoding_performed": False,
        "imputation_performed": False,
        "scaling_performed": False,
        "model_training_performed": False,
        "baseline_5D_k5_modified": False,
        "cohort_frozen": False,
        "approval_status": "PENDING_REVIEW",
    }

    feature_audit.to_csv(
        OUT / "230_feature_codebook_domain_audit.csv",
        index=False
    )
    code_audit.to_csv(
        OUT / "231_observed_code_frequency_audit.csv",
        index=False
    )
    dimension_audit.to_csv(
        OUT / "232_corrected_dimension_eligibility.csv",
        index=False
    )
    respondent_dimensions.to_csv(
        OUT / "233_corrected_respondent_eligibility.csv",
        index=False
    )

    with open(
        OUT / "234_stage2o_r_run_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(cohort_summary, f, indent=4)

    print("\nSTAGE 2O-R COMPLETED")
    print(json.dumps(cohort_summary, indent=4))
    print(f"\nOutputs saved to: {OUT}")


if __name__ == "__main__":
    main()