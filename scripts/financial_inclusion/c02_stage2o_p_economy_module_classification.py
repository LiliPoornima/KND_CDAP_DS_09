
from pathlib import Path
import json
from datetime import datetime, timezone

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = (
    ROOT / "data" / "financial_inclusion" / "raw"
    / "findex_microdata_2025_labelled_update112425.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "financial_inclusion" / "reports"
    / "20_economy_module_classification"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_FILE, low_memory=False)

if "economy" not in df.columns:
    raise ValueError("economy column not found.")


DIMENSIONS = {
    "Connectivity": [
        "con1", "internet_use", "con9", "con12"
    ],
    "Financial Access": [
        "account", "account_mob", "fin2"
    ],
    "Digital Financial Usage": [
        "anydigpayment", "pay_utilities",
        "receive_wages", "receive_transfers",
        "domestic_remittances"
    ],
    "Digital Safety": [
        "con18", "con19", "con21", "con23"
    ],
    "Financial Resilience": [
        "saved", "fin24a", "fin24b"
    ]
}

FEATURES = [
    variable
    for variables in DIMENSIONS.values()
    for variable in variables
]

missing = [v for v in FEATURES if v not in df.columns]

if missing:
    raise ValueError(f"Missing features: {missing}")


# ---------------------------------------------------------
# 1. Economy-level dimension availability
# ---------------------------------------------------------

rows = []

for economy, group in df.groupby("economy", dropna=False):

    record = {
        "economy": economy,
        "respondent_count": len(group)
    }

    dimension_presence = []

    for dimension, variables in DIMENSIONS.items():

        observed_counts = {
            v: int(group[v].notna().sum())
            for v in variables
        }

        observed_features = sum(
            count > 0 for count in observed_counts.values()
        )

        fully_observed_features = sum(
            count == len(group)
            for count in observed_counts.values()
        )

        dimension_present = observed_features > 0

        dimension_presence.append(dimension_present)

        record[f"{dimension}_observed_features"] = observed_features
        record[f"{dimension}_total_features"] = len(variables)
        record[f"{dimension}_present"] = dimension_present
        record[f"{dimension}_fully_observed_features"] = (
            fully_observed_features
        )

    record["dimensions_with_any_observation"] = sum(
        dimension_presence
    )

    record["all_five_dimensions_present"] = all(
        dimension_presence
    )

    record["all_19_features_have_observations"] = all(
        group[v].notna().any()
        for v in FEATURES
    )

    rows.append(record)


economy_df = pd.DataFrame(rows)


# ---------------------------------------------------------
# 2. Provisional economy availability group
# ---------------------------------------------------------

def classify(row):

    if row["all_19_features_have_observations"]:
        return "GROUP_A_ALL_19_FEATURES_OBSERVED"

    if row["all_five_dimensions_present"]:
        return "GROUP_B_ALL_5_DIMENSIONS_PARTIAL_FEATURES"

    return "GROUP_C_ONE_OR_MORE_DIMENSIONS_ABSENT"


economy_df["availability_group"] = economy_df.apply(
    classify, axis=1
)


# ---------------------------------------------------------
# 3. Respondent-level dimension availability
# ---------------------------------------------------------

respondent_df = df[["economy"]].copy()

for dimension, variables in DIMENSIONS.items():

    respondent_df[f"{dimension}_observed_features"] = (
        df[variables].notna().sum(axis=1)
    )

    respondent_df[f"{dimension}_has_observation"] = (
        respondent_df[
            f"{dimension}_observed_features"
        ] > 0
    )


dimension_flags = [
    f"{dimension}_has_observation"
    for dimension in DIMENSIONS
]

respondent_df["dimensions_with_any_observation"] = (
    respondent_df[dimension_flags].sum(axis=1)
)

respondent_df["all_five_dimensions_observed"] = (
    respondent_df["dimensions_with_any_observation"] == 5
)


# ---------------------------------------------------------
# 4. Respondent cohort summary
# ---------------------------------------------------------

cohort_summary = (
    respondent_df
    .groupby("dimensions_with_any_observation")
    .size()
    .reset_index(name="respondent_count")
)

cohort_summary["respondent_percent"] = (
    cohort_summary["respondent_count"]
    / len(respondent_df) * 100
).round(4)


# ---------------------------------------------------------
# 5. Economy group summary
# ---------------------------------------------------------

group_summary = (
    economy_df
    .groupby("availability_group")
    .agg(
        economy_count=("economy", "nunique"),
        respondent_count=("respondent_count", "sum")
    )
    .reset_index()
)

group_summary["respondent_percent"] = (
    group_summary["respondent_count"]
    / len(df) * 100
).round(4)


# ---------------------------------------------------------
# 6. Export
# ---------------------------------------------------------

economy_path = OUTPUT_DIR / "210_economy_dimension_availability.csv"
cohort_path = OUTPUT_DIR / "211_respondent_dimension_availability.csv"
cohort_summary_path = OUTPUT_DIR / "212_respondent_cohort_summary.csv"
group_path = OUTPUT_DIR / "213_economy_availability_group_summary.csv"
summary_path = OUTPUT_DIR / "214_stage2o_p_run_summary.json"
report_path = OUTPUT_DIR / "215_stage2o_p_run_report.md"

economy_df.to_csv(economy_path, index=False)
respondent_df.to_csv(cohort_path, index=False)
cohort_summary.to_csv(cohort_summary_path, index=False)
group_summary.to_csv(group_path, index=False)


summary = {
    "stage": "2O-P",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "respondents": len(df),
    "economies": int(df["economy"].nunique()),
    "selected_features": len(FEATURES),
    "dimensions": len(DIMENSIONS),
    "economy_groups": (
        group_summary.to_dict(orient="records")
    ),
    "respondents_with_all_five_dimensions": int(
        respondent_df["all_five_dimensions_observed"].sum()
    ),
    "raw_dataset_modified": False,
    "recoding_performed": False,
    "imputation_performed": False,
    "scaling_performed": False,
    "scores_calculated": False,
    "respondents_removed": False,
    "model_training_performed": False,
    "baseline_5D_k5_modified": False,
    "official_fielding_status_inferred": False,
    "approval_status": "PENDING_REVIEW"
}

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)


report = f"""# Stage 2O-P — Economy Module Classification

## Dataset

- Respondents: {len(df):,}
- Economies: {df['economy'].nunique()}
- Features: {len(FEATURES)}
- Dimensions: {len(DIMENSIONS)}

## Respondent availability

Respondents with observed values in all five dimensions:
{int(respondent_df['all_five_dimensions_observed'].sum()):,}

## Economy availability groups

{group_summary.to_string(index=False)}

## Interpretation

The groups represent observed dataset availability only.

They do not establish official questionnaire fielding,
module administration or respondent eligibility.

An observed value in a dimension does not establish that
all indicators in that dimension are observed.

No scoring, preprocessing or modelling was performed.

## Approval

Cohort design remains pending review.
"""

with open(report_path, "w", encoding="utf-8") as f:
    f.write(report)


print("\nSTAGE 2O-P COMPLETED")
print("=" * 55)
print("Respondents:", len(df))
print("Economies:", df["economy"].nunique())
print("Features:", len(FEATURES))
print("Dimensions:", len(DIMENSIONS))

print("\nEconomy availability groups:")
print(group_summary.to_string(index=False))

print("\nRespondent dimension availability:")
print(cohort_summary.to_string(index=False))

print("\nNo scores calculated.")
print("No respondents removed.")
print("Original baseline unchanged.")

print("\nOUTPUTS:")
for path in [
    economy_path,
    cohort_path,
    cohort_summary_path,
    group_path,
    summary_path,
    report_path
]:
    print(path)
