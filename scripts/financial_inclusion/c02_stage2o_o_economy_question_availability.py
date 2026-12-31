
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
    / "19_economy_question_availability"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_FILE, low_memory=False)

if "economy" not in df.columns:
    raise ValueError("Required economy column is missing.")

FEATURES = [
    "con1", "internet_use", "con9", "con12",
    "account", "account_mob", "fin2",
    "anydigpayment", "pay_utilities",
    "receive_wages", "receive_transfers",
    "domestic_remittances",
    "con18", "con19", "con21", "con23",
    "saved", "fin24a", "fin24b"
]

missing = [x for x in FEATURES if x not in df.columns]

if missing:
    raise ValueError(f"Missing variables: {missing}")


# -------------------------------------------------------
# 1. Economy-level feature availability
# -------------------------------------------------------

availability = []

for economy, group in df.groupby("economy", dropna=False):

    total = len(group)

    for variable in FEATURES:

        observed = int(group[variable].notna().sum())

        availability.append({
            "economy": economy,
            "respondent_count": total,
            "variable": variable,
            "observed_count": observed,
            "missing_count": total - observed,
            "observed_percent": round(
                observed / total * 100, 4
            )
        })

availability_df = pd.DataFrame(availability)


# -------------------------------------------------------
# 2. Phone-owner conditional coverage
# -------------------------------------------------------

phone_rules = {
    "con9": lambda x: x["con1"] == 1,
    "con12": lambda x: x["con1"] == 1,
    "con18": lambda x: x["con1"] == 1,
    "con21": lambda x: x["con1"] == 1,
    "con23": lambda x: x["con1"] == 1
}

phone_rows = []

for economy, group in df.groupby("economy", dropna=False):

    for child, eligibility_function in phone_rules.items():

        eligible = eligibility_function(group)
        observed = group[child].notna()

        eligible_n = int(eligible.sum())
        observed_eligible = int(
            (eligible & observed).sum()
        )

        observed_outside = int(
            ((~eligible) & observed).sum()
        )

        phone_rows.append({
            "economy": economy,
            "child_variable": child,
            "economy_respondents": len(group),
            "phone_owner_eligible_n": eligible_n,
            "observed_among_phone_owners": observed_eligible,
            "coverage_among_phone_owners_percent": (
                round(
                    observed_eligible / eligible_n * 100, 4
                )
                if eligible_n else None
            ),
            "observed_outside_phone_owner_group": observed_outside
        })

phone_df = pd.DataFrame(phone_rows)


# -------------------------------------------------------
# 3. Account/mobile money availability
# -------------------------------------------------------

account_rows = []

for economy, group in df.groupby("economy", dropna=False):

    total = len(group)

    for variable in ["account", "account_mob", "account_fin"]:

        if variable not in group.columns:
            continue

        observed = int(group[variable].notna().sum())

        account_rows.append({
            "economy": economy,
            "variable": variable,
            "respondent_count": total,
            "observed_count": observed,
            "observed_percent": round(
                observed / total * 100, 4
            )
        })

account_df = pd.DataFrame(account_rows)


# -------------------------------------------------------
# 4. Economy summary
# -------------------------------------------------------

economy_summary = (
    availability_df
    .groupby("economy")
    .agg(
        respondent_count=("respondent_count", "first"),
        features_with_any_observation=(
            "observed_count",
            lambda x: int((x > 0).sum())
        ),
        features_fully_observed=(
            "observed_percent",
            lambda x: int((x == 100).sum())
        )
    )
    .reset_index()
)


# -------------------------------------------------------
# 5. Summary
# -------------------------------------------------------

summary = {
    "stage": "2O-O",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "respondents": int(len(df)),
    "economies": int(df["economy"].nunique()),
    "features_audited": len(FEATURES),
    "economy_feature_rows": len(availability_df),
    "phone_conditional_rows": len(phone_df),
    "account_availability_rows": len(account_df),
    "raw_dataset_modified": False,
    "recoding_performed": False,
    "imputation_performed": False,
    "scaling_performed": False,
    "scores_calculated": False,
    "respondents_removed": False,
    "model_training_performed": False,
    "baseline_5D_k5_modified": False,
    "fielding_status_inferred": False,
    "approval_status": "PENDING_REVIEW"
}

availability_df.to_csv(
    OUTPUT_DIR / "200_economy_feature_availability.csv",
    index=False
)

phone_df.to_csv(
    OUTPUT_DIR / "201_phone_owner_conditional_coverage.csv",
    index=False
)

account_df.to_csv(
    OUTPUT_DIR / "202_account_variable_economy_availability.csv",
    index=False
)

economy_summary.to_csv(
    OUTPUT_DIR / "203_economy_coverage_summary.csv",
    index=False
)

with open(
    OUTPUT_DIR / "204_stage2o_o_run_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

report = f"""# Stage 2O-O — Economy-Level Question Availability Audit

## Dataset

- Respondents: {len(df):,}
- Economies: {df['economy'].nunique()}
- Features: {len(FEATURES)}

## Audits

- Economy-level feature availability
- Phone-owner conditional coverage
- Account variable availability
- Economy coverage summary

## Interpretation safeguards

Observed response availability does not prove that a question
was officially fielded in an economy.

Missing responses are not automatically negative answers.

Phone-owner eligibility is not sufficient to establish that
a question was available in every economy.

No scoring or preprocessing was performed.

## Approval

Question fielding and scoring rules remain pending review.
"""

with open(
    OUTPUT_DIR / "205_stage2o_o_run_report.md",
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

print("\nSTAGE 2O-O COMPLETED")
print("=" * 50)
print("Respondents:", len(df))
print("Economies:", df["economy"].nunique())
print("Features:", len(FEATURES))
print("Raw dataset modified: NO")
print("Scores calculated: NO")

print("\nOUTPUTS:")
for file in sorted(OUTPUT_DIR.iterdir()):
    print(file)
