"""
C02 Stage 2N - Account and Phone Module Discrepancy Diagnostics

Purpose:
1. Investigate fin26a/fin26b responses outside the codebook account-holder universe.
2. Examine country-level coverage and overlap for con18, con21, con23.
3. Produce diagnostic outputs only.

This script does NOT recode, impute, approve features, create scores, or cluster.
"""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "financial_inclusion" / "raw" / "findex_microdata_2025_labelled_update112425.csv"
OUT_DIR = ROOT / "outputs" / "financial_inclusion" / "reports" / "05_conditional_feature_expansion"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if not RAW_PATH.exists():
    raise FileNotFoundError(
        f"Raw dataset not found: {RAW_PATH}\n"
        "Check that the CSV is saved in data/financial_inclusion/raw/."
    )

df = pd.read_csv(RAW_PATH, low_memory=False)

REQUIRED = [
    "economy", "wpid_random", "account_fin", "account_mob", "account",
    "fin26a", "fin26b", "con1", "con18", "con21", "con23"
]
missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    raise KeyError(f"Required columns missing from raw dataset: {missing}")

def num(col):
    return pd.to_numeric(df[col], errors="coerce")

def yes(col):
    return num(col).eq(1)

def valid_response(series):
    # For fin26a/fin26b and con18/con21/con23, substantive yes/no codes are 1 and 2.
    return pd.to_numeric(series, errors="coerce").isin([1, 2])

# ---------------------------------------------------------------------
# 1. Account-holder universe and fin26a/fin26b discrepancies
# ---------------------------------------------------------------------
account_fin = yes("account_fin")
account_mob = yes("account_mob")
account_union = account_fin | account_mob
account_constructed = yes("account")

account_comparison = pd.DataFrame([
    {
        "comparison": "account vs account_fin OR account_mob",
        "n_total": len(df),
        "n_agreement": int(account_constructed.eq(account_union).sum()),
        "n_disagreement": int(account_constructed.ne(account_union).sum()),
    }
])

account_rows = []
for child in ["fin26a", "fin26b"]:
    child_num = num(child)
    child_nonmissing = child_num.notna()
    child_valid = valid_response(df[child])
    outside = child_nonmissing & ~account_union
    inside = child_nonmissing & account_union

    account_rows.append({
        "child_variable": child,
        "total_nonmissing_child_responses": int(child_nonmissing.sum()),
        "valid_responses_inside_account_union": int((child_valid & account_union).sum()),
        "nonmissing_responses_inside_account_union": int(inside.sum()),
        "valid_responses_outside_account_union": int((child_valid & ~account_union).sum()),
        "nonmissing_responses_outside_account_union": int(outside.sum()),
        "valid_coverage_among_account_union_percent": round(
            100 * (child_valid & account_union).sum() / account_union.sum(), 3
        ) if account_union.sum() else np.nan,
        "account_fin_yes_n": int(account_fin.sum()),
        "account_mob_yes_n": int(account_mob.sum()),
        "account_union_yes_n": int(account_union.sum()),
    })

pd.DataFrame(account_rows).to_csv(
    OUT_DIR / "45_fin26_account_universe_summary.csv", index=False
)
account_comparison.to_csv(
    OUT_DIR / "46_account_constructed_union_comparison.csv", index=False
)

# Cross-tabulate the raw child response codes by account eligibility.
cross_tabs = []
for child in ["fin26a", "fin26b"]:
    tmp = pd.DataFrame({
        "account_union_status": np.where(account_union, "Account holder", "Not account holder"),
        "child_response": num(child).map(
            lambda x: "<MISSING>" if pd.isna(x) else str(int(x)) if float(x).is_integer() else str(x)
        )
    })
    tab = pd.crosstab(tmp["account_union_status"], tmp["child_response"], dropna=False)
    for group in tab.index:
        for code in tab.columns:
            cross_tabs.append({
                "child_variable": child,
                "account_union_status": group,
                "raw_child_response_code": code,
                "frequency": int(tab.loc[group, code])
            })
pd.DataFrame(cross_tabs).to_csv(
    OUT_DIR / "47_fin26_response_by_account_status.csv", index=False
)

# Economy-level diagnostics for outside-universe child responses.
economy_rows = []
for economy, idx in df.groupby("economy", dropna=False).groups.items():
    ix = pd.Index(idx)
    elig = account_union.loc[ix]
    for child in ["fin26a", "fin26b"]:
        child_vals = num(child).loc[ix]
        nonmissing = child_vals.notna()
        valid = child_vals.isin([1, 2])
        economy_rows.append({
            "economy": economy,
            "child_variable": child,
            "economy_respondents": len(ix),
            "account_union_eligible_n": int(elig.sum()),
            "valid_inside_account_union_n": int((valid & elig).sum()),
            "nonmissing_outside_account_union_n": int((nonmissing & ~elig).sum()),
            "valid_outside_account_union_n": int((valid & ~elig).sum()),
            "outside_response_1_n": int(((child_vals == 1) & ~elig).sum()),
            "outside_response_2_n": int(((child_vals == 2) & ~elig).sum()),
        })
pd.DataFrame(economy_rows).to_csv(
    OUT_DIR / "48_fin26_outside_account_by_economy.csv", index=False
)

# ---------------------------------------------------------------------
# 2. Phone-module coverage and overlap
# ---------------------------------------------------------------------
phone_owner = yes("con1")
phone_vars = ["con18", "con21", "con23"]

phone_rows = []
overlap_rows = []
for economy, idx in df.groupby("economy", dropna=False).groups.items():
    ix = pd.Index(idx)
    owner = phone_owner.loc[ix]
    row = {
        "economy": economy,
        "economy_respondents": len(ix),
        "phone_owners_n": int(owner.sum()),
    }
    for child in phone_vars:
        vals = num(child).loc[ix]
        valid = vals.isin([1, 2])
        row[f"{child}_valid_n"] = int((valid & owner).sum())
        row[f"{child}_nonmissing_n"] = int((vals.notna() & owner).sum())
        row[f"{child}_valid_coverage_among_phone_owners_percent"] = round(
            100 * (valid & owner).sum() / owner.sum(), 3
        ) if owner.sum() else np.nan
    phone_rows.append(row)

# Respondent-level availability pattern, summarized without exposing respondent IDs.
availability = pd.DataFrame({
    "con18_valid": num("con18").isin([1, 2]),
    "con21_valid": num("con21").isin([1, 2]),
    "con23_valid": num("con23").isin([1, 2]),
    "phone_owner": phone_owner
})
availability = availability[availability["phone_owner"]]
pattern_counts = (
    availability.groupby(["con18_valid", "con21_valid", "con23_valid"], dropna=False)
    .size().reset_index(name="respondent_count")
)
pattern_counts["availability_pattern"] = pattern_counts.apply(
    lambda r: "".join([
        "1" if r["con18_valid"] else "0",
        "1" if r["con21_valid"] else "0",
        "1" if r["con23_valid"] else "0"
    ]), axis=1
)
pattern_counts = pattern_counts[[
    "availability_pattern", "con18_valid", "con21_valid", "con23_valid", "respondent_count"
]]

pd.DataFrame(phone_rows).to_csv(
    OUT_DIR / "49_phone_module_coverage_by_economy.csv", index=False
)
pattern_counts.to_csv(
    OUT_DIR / "50_phone_variable_availability_overlap.csv", index=False
)

# Overall dataset and module summary.
summary = pd.DataFrame([
    {"metric": "raw_rows", "value": len(df)},
    {"metric": "economies", "value": df["economy"].nunique()},
    {"metric": "phone_owners_con1_eq_1", "value": int(phone_owner.sum())},
    {"metric": "con18_valid_responses", "value": int(num("con18").isin([1, 2]).sum())},
    {"metric": "con21_valid_responses", "value": int(num("con21").isin([1, 2]).sum())},
    {"metric": "con23_valid_responses", "value": int(num("con23").isin([1, 2]).sum())},
    {"metric": "account_union_yes", "value": int(account_union.sum())},
    {"metric": "account_vs_union_disagreements", "value": int(account_constructed.ne(account_union).sum())},
])
summary.to_csv(OUT_DIR / "51_stage2n_overall_summary.csv", index=False)

print("Stage 2N diagnostics completed.")
print(f"Rows: {len(df):,} | Economies: {df['economy'].nunique():,}")
print(f"Output directory: {OUT_DIR}")
for name in [
    "45_fin26_account_universe_summary.csv",
    "46_account_constructed_union_comparison.csv",
    "47_fin26_response_by_account_status.csv",
    "48_fin26_outside_account_by_economy.csv",
    "49_phone_module_coverage_by_economy.csv",
    "50_phone_variable_availability_overlap.csv",
    "51_stage2n_overall_summary.csv",
]:
    print(f" - {name}")
