
from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd


# ============================================================
# STAGE 2O-Q
# Substantive Response and Cohort Eligibility Reconciliation
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = (
    ROOT / "data" / "financial_inclusion" / "raw"
    / "findex_microdata_2025_labelled_update112425.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "financial_inclusion" / "reports"
    / "21_substantive_cohort_reconciliation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 1. Valid substantive response domains
# ------------------------------------------------------------

VALID_CODES = {
    "con1": [1, 2],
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
    "fin24b": [1, 2, 3, 4]
}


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

MINIMUMS = {
    "Connectivity": 2,
    "Financial Access": 2,
    "Digital Financial Usage": 3,
    "Digital Safety": 2,
    "Financial Resilience": 2
}

FEATURES = list(VALID_CODES.keys())


# ------------------------------------------------------------
# 2. Load and validate
# ------------------------------------------------------------

if not RAW_FILE.exists():
    raise FileNotFoundError(RAW_FILE)

df = pd.read_csv(RAW_FILE, low_memory=False)

required = FEATURES + ["economy"]

missing = [x for x in required if x not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if "wpid_random" in df.columns:
    duplicate_ids = int(
        df["wpid_random"].duplicated().sum()
    )
else:
    duplicate_ids = None


# ------------------------------------------------------------
# 3. Response status audit
# ------------------------------------------------------------

status_rows = []
feature_valid_flags = pd.DataFrame(index=df.index)

for variable, valid_codes in VALID_CODES.items():

    series = df[variable]

    substantive = series.isin(valid_codes)
    missing_mask = series.isna()
    special = series.notna() & ~substantive

    feature_valid_flags[variable] = substantive

    status_rows.append({
        "variable": variable,
        "valid_substantive_count": int(substantive.sum()),
        "valid_substantive_percent": round(
            substantive.mean() * 100, 4
        ),
        "special_or_unexpected_count": int(special.sum()),
        "special_or_unexpected_percent": round(
            special.mean() * 100, 4
        ),
        "missing_count": int(missing_mask.sum()),
        "missing_percent": round(
            missing_mask.mean() * 100, 4
        ),
        "valid_codes_used": ",".join(
            str(x) for x in valid_codes
        )
    })

status_df = pd.DataFrame(status_rows)


# ------------------------------------------------------------
# 4. Dimension-level substantive eligibility
# ------------------------------------------------------------

dimension_flags = pd.DataFrame(index=df.index)

dimension_count_rows = []

for dimension, variables in DIMENSIONS.items():

    valid_count = feature_valid_flags[variables].sum(axis=1)

    minimum = MINIMUMS[dimension]

    eligible = valid_count >= minimum

    dimension_flags[f"{dimension}_valid_count"] = valid_count
    dimension_flags[f"{dimension}_eligible"] = eligible

    dimension_count_rows.append({
        "dimension": dimension,
        "feature_count": len(variables),
        "minimum_substantive_features": minimum,
        "eligible_respondents": int(eligible.sum()),
        "eligible_percent": round(
            eligible.mean() * 100, 4
        ),
        "ineligible_respondents": int((~eligible).sum())
    })

dimension_summary = pd.DataFrame(dimension_count_rows)


# ------------------------------------------------------------
# 5. Five-dimension cohort
# ------------------------------------------------------------

eligible_columns = [
    f"{dimension}_eligible"
    for dimension in DIMENSIONS
]

dimension_flags["eligible_dimensions_count"] = (
    dimension_flags[eligible_columns].sum(axis=1)
)

dimension_flags["eligible_all_five_dimensions"] = (
    dimension_flags["eligible_dimensions_count"] == 5
)

dimension_flags["eligible_at_least_four_dimensions"] = (
    dimension_flags["eligible_dimensions_count"] >= 4
)

dimension_flags["eligible_at_least_three_dimensions"] = (
    dimension_flags["eligible_dimensions_count"] >= 3
)

dimension_flags["economy"] = df["economy"].values

if "wpid_random" in df.columns:
    dimension_flags["wpid_random"] = df["wpid_random"].values


# ------------------------------------------------------------
# 6. Cohort summary
# ------------------------------------------------------------

cohort_summary = (
    dimension_flags
    .groupby("eligible_dimensions_count")
    .size()
    .reset_index(name="respondent_count")
)

cohort_summary["respondent_percent"] = (
    cohort_summary["respondent_count"]
    / len(df) * 100
).round(4)


# ------------------------------------------------------------
# 7. Economy-level substantive cohort coverage
# ------------------------------------------------------------

economy_rows = []

for economy, indices in df.groupby("economy").groups.items():

    positions = list(indices)

    subset = dimension_flags.loc[positions]

    economy_rows.append({
        "economy": economy,
        "respondent_count": len(subset),
        "connectivity_eligible": int(
            subset["Connectivity_eligible"].sum()
        ),
        "financial_access_eligible": int(
            subset["Financial Access_eligible"].sum()
        ),
        "digital_usage_eligible": int(
            subset["Digital Financial Usage_eligible"].sum()
        ),
        "digital_safety_eligible": int(
            subset["Digital Safety_eligible"].sum()
        ),
        "financial_resilience_eligible": int(
            subset["Financial Resilience_eligible"].sum()
        ),
        "all_five_eligible": int(
            subset["eligible_all_five_dimensions"].sum()
        )
    })

economy_summary = pd.DataFrame(economy_rows)


# ------------------------------------------------------------
# 8. Compare observed vs substantive eligibility
# ------------------------------------------------------------

observed_comparison = []

for dimension, variables in DIMENSIONS.items():

    observed_count = df[variables].notna().sum(axis=1)

    substantive_count = (
        feature_valid_flags[variables].sum(axis=1)
    )

    observed_eligible = (
        observed_count >= MINIMUMS[dimension]
    )

    substantive_eligible = (
        substantive_count >= MINIMUMS[dimension]
    )

    observed_comparison.append({
        "dimension": dimension,
        "observed_eligible_count": int(
            observed_eligible.sum()
        ),
        "substantive_eligible_count": int(
            substantive_eligible.sum()
        ),
        "observed_only_eligible_count": int(
            (observed_eligible & ~substantive_eligible).sum()
        ),
        "substantive_eligibility_percent": round(
            substantive_eligible.mean() * 100, 4
        )
    })

comparison_df = pd.DataFrame(observed_comparison)


# ------------------------------------------------------------
# 9. Save outputs
# ------------------------------------------------------------

outputs = {
    "220_feature_substantive_response_audit.csv": status_df,
    "221_dimension_substantive_eligibility.csv": dimension_summary,
    "222_respondent_substantive_cohort.csv": dimension_flags,
    "223_substantive_cohort_distribution.csv": cohort_summary,
    "224_economy_substantive_cohort_coverage.csv": economy_summary,
    "225_observed_vs_substantive_comparison.csv": comparison_df
}

for filename, table in outputs.items():
    table.to_csv(OUTPUT_DIR / filename, index=False)


summary = {
    "stage": "2O-Q",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "respondents": int(len(df)),
    "economies": int(df["economy"].nunique()),
    "features": len(FEATURES),
    "dimensions": len(DIMENSIONS),
    "duplicate_respondent_ids": duplicate_ids,
    "all_five_dimension_eligible": int(
        dimension_flags["eligible_all_five_dimensions"].sum()
    ),
    "at_least_four_dimensions_eligible": int(
        dimension_flags["eligible_at_least_four_dimensions"].sum()
    ),
    "at_least_three_dimensions_eligible": int(
        dimension_flags["eligible_at_least_three_dimensions"].sum()
    ),
    "scores_calculated": False,
    "recoding_performed": False,
    "imputation_performed": False,
    "scaling_performed": False,
    "respondents_removed": False,
    "raw_dataset_modified": False,
    "model_training_performed": False,
    "baseline_5D_k5_modified": False,
    "cohort_frozen": False,
    "approval_status": "PENDING_REVIEW"
}

summary_path = OUTPUT_DIR / "226_stage2o_q_run_summary.json"

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)


report = f"""# Stage 2O-Q — Substantive Cohort Reconciliation

## Dataset

- Respondents: {len(df):,}
- Economies: {df['economy'].nunique()}
- Selected features: {len(FEATURES)}
- Dimensions: {len(DIMENSIONS)}

## Five-dimension eligibility

Respondents eligible for all five dimensions:
{summary['all_five_dimension_eligible']:,}

Respondents eligible for at least four dimensions:
{summary['at_least_four_dimensions_eligible']:,}

Respondents eligible for at least three dimensions:
{summary['at_least_three_dimensions_eligible']:,}

## Method

Eligibility is based on substantive response domains.
Special and unexpected codes do not count as substantive answers.

Structural missingness is not recoded as a negative response.

## Safeguards

- No scores calculated.
- No raw values changed.
- No imputation or scaling.
- No respondents removed.
- No model trained.
- Original 5D_k5 baseline unchanged.

## Approval

Cohort is not frozen. Results require review.
"""

report_path = OUTPUT_DIR / "227_stage2o_q_run_report.md"

with open(report_path, "w", encoding="utf-8") as f:
    f.write(report)


print("\nSTAGE 2O-Q COMPLETED")
print("=" * 55)

print("Respondents:", len(df))
print("Economies:", df["economy"].nunique())

print("\nDimension eligibility:")
print(dimension_summary.to_string(index=False))

print("\nCohort distribution:")
print(cohort_summary.to_string(index=False))

print("\nObserved vs substantive:")
print(comparison_df.to_string(index=False))

print("\nAll-five eligible:",
      summary["all_five_dimension_eligible"])

print("\nNo scores calculated.")
print("No data modified.")
print("Cohort not frozen.")
