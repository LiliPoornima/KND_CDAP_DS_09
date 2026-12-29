from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.cwd()

RAW_FILE = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
OUT_DIR = ROOT / "outputs/financial_inclusion/reports/05_conditional_feature_expansion"

OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_FILE, low_memory=False)

ID = "wpid_random"

assert ID in df.columns
assert df[ID].notna().all()
assert df[ID].is_unique

# Parent-child relationships to investigate.
# These are diagnostic pairs, NOT automatic eligibility approvals.
PAIRS = [
    ("con1", "con9"),
    ("con9", "con10"),
    ("con14", "con15"),
    ("con14", "con16"),
    ("con18", "con19"),
    ("con21", "con22"),
    ("account_fin", "fin25e2"),
    ("account_mob", "fin25e2"),
    ("fin25e2", "fin25e3"),
    ("fin25e2", "fin25e4"),
    ("account_fin", "fin26a"),
    ("account_mob", "fin26a"),
    ("account_fin", "fin26b"),
    ("account_mob", "fin26b"),
    ("fin24", "fin24a"),
    ("fin24", "fin24b")
]

def value_label(series):
    return series.astype("string").fillna("<MISSING>")

# ------------------------------------------------------------
# 1. Parent-child response cross-tabulations
# ------------------------------------------------------------

cross_tabs = []

for parent, child in PAIRS:
    if parent not in df.columns or child not in df.columns:
        continue

    temp = pd.DataFrame({
        "parent_response": value_label(df[parent]),
        "child_response": value_label(df[child])
    })

    tab = pd.crosstab(
        temp["parent_response"],
        temp["child_response"],
        dropna=False
    )

    for parent_value in tab.index:
        for child_value in tab.columns:
            cross_tabs.append({
                "parent_variable": parent,
                "child_variable": child,
                "parent_response": parent_value,
                "child_response": child_value,
                "respondent_count": int(tab.loc[parent_value, child_value])
            })

pd.DataFrame(cross_tabs).to_csv(
    OUT_DIR / "08_parent_child_routing_crosstabs.csv",
    index=False
)

# ------------------------------------------------------------
# 2. Pair-level routing diagnostic summary
# ------------------------------------------------------------

pair_summary = []

for parent, child in PAIRS:
    if parent not in df.columns or child not in df.columns:
        pair_summary.append({
            "parent_variable": parent,
            "child_variable": child,
            "status": "VARIABLE_NOT_FOUND"
        })
        continue

    parent_observed = df[parent].notna()
    child_observed = df[child].notna()

    pair_summary.append({
        "parent_variable": parent,
        "child_variable": child,
        "parent_observed_count": int(parent_observed.sum()),
        "child_observed_count": int(child_observed.sum()),
        "both_observed_count": int((parent_observed & child_observed).sum()),
        "child_observed_parent_missing": int((~parent_observed & child_observed).sum()),
        "child_missing_parent_observed": int((parent_observed & ~child_observed).sum()),
        "parent_missing_child_missing": int((~parent_observed & ~child_observed).sum()),
        "status": "MANUAL_ROUTING_REVIEW"
    })

pd.DataFrame(pair_summary).to_csv(
    OUT_DIR / "09_parent_child_routing_summary.csv",
    index=False
)

# ------------------------------------------------------------
# 3. Detailed distributions for selected candidates
# ------------------------------------------------------------

CANDIDATES = [
    "con1", "internet_use", "con9", "con10", "con11",
    "con12", "con14", "con15", "con16",
    "account_fin", "account_mob", "account", "dig_account",
    "anydigpayment", "merchantpay_dig",
    "fin25e2", "fin25e3", "fin25e4",
    "fin26a", "fin26b", "fin28", "fin29",
    "fin31a", "fin31b", "fin34a", "fin34b",
    "con18", "con19", "con21", "con22", "con23",
    "saved", "fin17a", "fin17c", "fin19", "fin20",
    "fin24", "fin24a", "fin24b"
]

distribution_rows = []

for variable in CANDIDATES:
    if variable not in df.columns:
        distribution_rows.append({
            "variable": variable,
            "response": "",
            "count": np.nan,
            "percentage": np.nan,
            "status": "NOT_FOUND"
        })
        continue

    counts = df[variable].value_counts(dropna=False)

    for value, count in counts.items():
        distribution_rows.append({
            "variable": variable,
            "response": "<MISSING>" if pd.isna(value) else str(value),
            "count": int(count),
            "percentage": round(count / len(df) * 100, 3),
            "status": "RAW_DISTRIBUTION"
        })

pd.DataFrame(distribution_rows).to_csv(
    OUT_DIR / "10_selected_candidate_distributions.csv",
    index=False
)

# ------------------------------------------------------------
# 4. Verify the previous baseline coverage issue
# ------------------------------------------------------------

baseline_vars = ["con1", "internet_use"]

baseline_rows = []

for variable in baseline_vars:
    if variable not in df.columns:
        continue

    baseline_rows.append({
        "variable": variable,
        "raw_rows": len(df),
        "non_missing": int(df[variable].notna().sum()),
        "missing": int(df[variable].isna().sum()),
        "unique_ids": int(df.loc[df[variable].notna(), ID].nunique()),
        "coverage_percent": round(df[variable].notna().mean() * 100, 3)
    })

pd.DataFrame(baseline_rows).to_csv(
    OUT_DIR / "11_baseline_coverage_raw_check.csv",
    index=False
)

print("\nROUTING DIAGNOSTIC COMPLETED")
print("Created:")
print("08_parent_child_routing_crosstabs.csv")
print("09_parent_child_routing_summary.csv")
print("10_selected_candidate_distributions.csv")
print("11_baseline_coverage_raw_check.csv")
print("\nNo features approved.")
print("No scores calculated.")
print("No clustering performed.")
