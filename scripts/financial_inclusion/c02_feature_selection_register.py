from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.cwd()

RAW_FILE = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
OUT_DIR = ROOT / "outputs/financial_inclusion/reports/05_conditional_feature_expansion"

OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_FILE, low_memory=False)

# All 199 columns must be examined.
all_columns = list(df.columns)

# Candidate groups and their research relevance.
GROUPS = {
    "connectivity": {
        "variables": [
            "con1", "internet_use", "con9", "con10", "con11",
            "con12", "con13", "con14", "con15", "con16"
        ],
        "relevance": "Digital connectivity, device access and ability to use communication technology."
    },
    "financial_access": {
        "variables": [
            "account_fin", "account_mob", "account", "dig_account"
        ],
        "relevance": "Access to formal financial institutions and mobile money services."
    },
    "digital_financial_usage": {
        "variables": [
            "anydigpayment", "merchantpay_dig",
            "fin25e2", "fin25e3", "fin25e4",
            "fin26a", "fin26b", "fin28", "fin29",
            "fin31a", "fin31b", "fin34a", "fin34b"
        ],
        "relevance": "Actual use of digital financial channels and transactions."
    },
    "digital_safety": {
        "variables": [
            "con18", "con19", "con21", "con22", "con23"
        ],
        "relevance": "Digital protection practices, exposure to fraud and online safety risks."
    },
    "financial_resilience": {
        "variables": [
            "saved", "fin17a", "fin17c", "fin19",
            "fin20", "fin24", "fin24a", "fin24b"
        ],
        "relevance": "Savings behaviour, emergency funding and ability to manage financial shocks."
    }
}

# ---------------------------------------------------------
# 1. Complete raw column inventory
# ---------------------------------------------------------

inventory = []

for col in all_columns:
    series = df[col]

    if col in ["wpid_random"]:
        category = "IDENTIFIER"
    elif col.lower().startswith("con"):
        category = "CONNECTIVITY_OR_SAFETY_CANDIDATE"
    elif col.lower().startswith("fin"):
        category = "FINANCIAL_INCLUSION_CANDIDATE"
    elif col.lower() in ["account", "account_fin", "account_mob",
                         "dig_account", "anydigpayment",
                         "merchantpay_dig", "internet_use", "saved",
                         "borrowed"]:
        category = "FINANCIAL_INCLUSION_CANDIDATE"
    else:
        category = "OTHER_OR_PROFILE_VARIABLE"

    inventory.append({
        "variable": col,
        "category_from_name_only": category,
        "non_missing": int(series.notna().sum()),
        "missing": int(series.isna().sum()),
        "missing_percent": round(series.isna().mean() * 100, 3),
        "unique_values": int(series.nunique(dropna=True)),
        "observed_values": " | ".join(
            map(str, sorted(series.dropna().unique().tolist(), key=str))
        )
    })

inventory_df = pd.DataFrame(inventory)
inventory_df.to_csv(
    OUT_DIR / "12_complete_raw_column_inventory.csv",
    index=False
)

# ---------------------------------------------------------
# 2. Find potentially relevant columns not in the first list
# ---------------------------------------------------------

previously_listed = set()

for group in GROUPS.values():
    previously_listed.update(group["variables"])

unreviewed = inventory_df[
    inventory_df["variable"].apply(
        lambda x: (
            x.lower().startswith("con")
            or x.lower().startswith("fin")
            or x.lower() in [
                "account", "account_fin", "account_mob",
                "dig_account", "anydigpayment",
                "merchantpay_dig", "internet_use", "saved",
                "borrowed"
            ]
        )
    )
    & ~inventory_df["variable"].isin(previously_listed)
].copy()

unreviewed["review_status"] = "NEW_CANDIDATE_REQUIRES_SEMANTIC_REVIEW"

unreviewed.to_csv(
    OUT_DIR / "13_unreviewed_potential_variables.csv",
    index=False
)

# ---------------------------------------------------------
# 3. Build feature selection register template
# ---------------------------------------------------------

register_rows = []

for dimension, details in GROUPS.items():
    for variable in details["variables"]:
        if variable not in df.columns:
            continue

        register_rows.append({
            "variable": variable,
            "proposed_dimension": dimension,
            "research_relevance": details["relevance"],
            "present_in_original_dataset": True,
            "non_missing_count": int(df[variable].notna().sum()),
            "missing_percent": round(df[variable].isna().mean() * 100, 3),
            "codebook_definition_verified": "PENDING",
            "response_codes_verified": "PENDING",
            "eligibility_and_routing_verified": "PENDING",
            "redundancy_checked": "PENDING",
            "feature_role": "PENDING",
            "selection_decision": "PENDING_REVIEW",
            "reason_for_decision": ""
        })

register_df = pd.DataFrame(register_rows)

register_df.to_csv(
    OUT_DIR / "14_feature_selection_register_template.csv",
    index=False
)

# ---------------------------------------------------------
# 4. Create candidate dimension summary
# ---------------------------------------------------------

summary_rows = []

for dimension, details in GROUPS.items():
    variables = [v for v in details["variables"] if v in df.columns]

    summary_rows.append({
        "dimension": dimension,
        "candidate_count": len(variables),
        "research_relevance": details["relevance"],
        "decision": "PENDING_CODEBOOK_AND_ROUTING_REVIEW"
    })

pd.DataFrame(summary_rows).to_csv(
    OUT_DIR / "15_candidate_dimension_summary.csv",
    index=False
)

print("\nSTAGE 2D COLUMN SCAN COMPLETED")
print(f"Original dataset columns: {len(all_columns)}")
print(f"Variables in initial candidate groups: {len(previously_listed)}")
print(f"New unreviewed potential variables: {len(unreviewed)}")

print("\nCreated:")
print("12_complete_raw_column_inventory.csv")
print("13_unreviewed_potential_variables.csv")
print("14_feature_selection_register_template.csv")
print("15_candidate_dimension_summary.csv")

print("\nNo variables approved.")
print("No dimension scores calculated.")
print("No data rows removed.")
print("No baseline or clustering model changed.")
