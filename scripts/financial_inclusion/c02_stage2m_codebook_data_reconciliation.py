"""
C02 Experiment 2 - Stage 2M: Codebook-to-data routing reconciliation

This stage corrects the routing interpretations identified during Stage 2L.

Codebook routing to test:
- con19: respondents with a PIN/password (con18 = 1)
- con22: respondents who received scam contact (con21 = 1)
- con23: respondents with a mobile phone (con1 = 1)
- fin24a: respondents reporting a main source of emergency funds (fin24 = 1..6)
- fin24b: no equivalent conditional note in the codebook; inspect across all rows
- fin26a and fin26b: respondents with a bank or mobile money account;
  compare the child responses against account, account_fin, account_mob,
  and their union because the previous audit found discrepancies.
- fin28: domestic remittance senders (fh1 = 1)
- fin29: domestic remittance recipients (fh2 = 1)

The script only diagnoses patterns. It does not infer final missingness,
approve features, recode, impute, score, sample, or cluster.

Run from repository root:
python scripts/financial_inclusion/c02_stage2m_codebook_data_reconciliation.py
"""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = (
    ROOT / "data" / "financial_inclusion" / "raw"
    / "findex_microdata_2025_labelled_update112425.csv"
)
OUT_DIR = (
    ROOT / "outputs" / "financial_inclusion" / "reports"
    / "05_conditional_feature_expansion"
)

OUT_ROUTING = OUT_DIR / "40_codebook_routing_reconciliation.csv"
OUT_ACCOUNT = OUT_DIR / "41_account_child_response_diagnostics.csv"
OUT_PHONE = OUT_DIR / "42_phone_child_response_diagnostics.csv"
OUT_FIN24 = OUT_DIR / "43_fin24_response_diagnostics.csv"
OUT_ECONOMY = OUT_DIR / "44_routing_coverage_by_economy.csv"

if not RAW_FILE.exists():
    raise FileNotFoundError(f"Raw dataset not found: {RAW_FILE}")

df = pd.read_csv(RAW_FILE, low_memory=False)
n = len(df)

def numeric(col):
    if col not in df.columns:
        raise KeyError(f"Required column '{col}' is missing from raw data.")
    return pd.to_numeric(df[col], errors="coerce")

def yes(col):
    return numeric(col).eq(1)

def status_counts(child, parent_mask, parent_label):
    x = numeric(child)
    dk_refused = {
        "con18": ([8], [9]), "con19": ([8], [9]),
        "con21": ([8], [9]), "con22": ([8], [9]),
        "con23": ([8], [9]),
        "fin26a": ([3], [4]), "fin26b": ([3], [4]),
        "fin24a": ([4], [5]), "fin24b": ([5], [6]),
        "fin28": ([3], [4]), "fin29": ([3], [4]),
    }
    dk, refused = dk_refused.get(child, ([], []))
    valid = x.notna() & ~x.isin(dk) & ~x.isin(refused)
    result = {
        "child_variable": child,
        "parent_rule": parent_label,
        "parent_eligible_n": int(parent_mask.sum()),
        "valid_observed_inside_parent_n": int((parent_mask & valid).sum()),
        "dk_inside_parent_n": int((parent_mask & x.isin(dk)).sum()),
        "refused_inside_parent_n": int((parent_mask & x.isin(refused)).sum()),
        "blank_inside_parent_n": int((parent_mask & x.isna()).sum()),
        "valid_observed_outside_parent_n": int((~parent_mask & valid).sum()),
        "all_nonmissing_child_n": int(x.notna().sum()),
    }
    result["valid_coverage_inside_parent_percent"] = (
        round(result["valid_observed_inside_parent_n"] /
              result["parent_eligible_n"] * 100, 3)
        if result["parent_eligible_n"] else None
    )
    return result

routing_rows = []
account_rows = []
phone_rows = []
fin24_rows = []
economy_rows = []

# ------------------------------------------------------------
# 1. Codebook routing rules: correct parent hypotheses
# ------------------------------------------------------------
rules = [
    ("con19", yes("con18"), "con18 = 1; respondent has phone lock"),
    ("con22", yes("con21"), "con21 = 1; respondent received scam contact"),
    ("con23", yes("con1"), "con1 = 1; respondent has mobile phone"),
    ("fin24a", numeric("fin24").isin([1, 2, 3, 4, 5, 6]),
     "fin24 in 1..6; reported a main source of emergency funds"),
    ("fin24b", pd.Series(True, index=df.index),
     "All respondents for diagnostic; no separate fin24b conditional note identified"),
    ("fin28", yes("fh1"), "fh1 = 1; made domestic remittance"),
    ("fin29", yes("fh2"), "fh2 = 1; received domestic remittance"),
]

for child, parent_mask, label in rules:
    if child in df.columns:
        routing_rows.append(status_counts(child, parent_mask, label))

# ------------------------------------------------------------
# 2. Account variables: compare parent definitions
# ------------------------------------------------------------
account_masks = {
    "account = 1 (constructed account)": yes("account"),
    "account_fin = 1": yes("account_fin"),
    "account_mob = 1": yes("account_mob"),
    "account_fin = 1 OR account_mob = 1": (
        yes("account_fin") | yes("account_mob")
    ),
}

for parent_label, mask in account_masks.items():
    for child in ["fin26a", "fin26b"]:
        if child in df.columns:
            row = status_counts(child, mask, parent_label)
            account_rows.append(row)

# Pairwise account-variable agreement.
# Do not refer to a synthetic column named account_fin_or_mob: it is
# calculated here as the logical union of account_fin and account_mob.
account_comparisons = [
    ("account", "account_fin", yes("account"), yes("account_fin")),
    ("account", "account_mob", yes("account"), yes("account_mob")),
    ("account", "account_fin OR account_mob", yes("account"),
     (yes("account_fin") | yes("account_mob"))),
]

for left_label, right_label, left_values, right_values in account_comparisons:
    agreement = left_values.eq(right_values)
    account_rows.append({
        "child_variable": f"{left_label}_vs_{right_label}",
        "parent_rule": "Binary agreement diagnostic",
        "parent_eligible_n": n,
        "valid_observed_inside_parent_n": int(agreement.sum()),
        "dk_inside_parent_n": None,
        "refused_inside_parent_n": None,
        "blank_inside_parent_n": None,
        "valid_observed_outside_parent_n": int((~agreement).sum()),
        "all_nonmissing_child_n": n,
        "valid_coverage_inside_parent_percent": round(agreement.mean() * 100, 3),
    })

# ------------------------------------------------------------
# 3. Phone item routing and code distributions
# ------------------------------------------------------------
phone_parents = {
    "con18": ("con1 = 1 (phone owner)", yes("con1")),
    "con19": ("con18 = 1 (has phone lock)", yes("con18")),
    "con21": ("con1 = 1 (phone owner)", yes("con1")),
    "con22": ("con21 = 1 (received scam contact)", yes("con21")),
    "con23": ("con1 = 1 (phone owner)", yes("con1")),
}

for child, (label, mask) in phone_parents.items():
    row = status_counts(child, mask, label)
    phone_rows.append(row)

    vals = numeric(child)
    for code, count in vals.value_counts(dropna=False).sort_index(key=lambda s: s.astype(str)).items():
        phone_rows.append({
            "child_variable": child,
            "parent_rule": f"Raw code distribution; {label}",
            "parent_eligible_n": None,
            "valid_observed_inside_parent_n": None,
            "dk_inside_parent_n": None,
            "refused_inside_parent_n": None,
            "blank_inside_parent_n": None,
            "valid_observed_outside_parent_n": None,
            "all_nonmissing_child_n": int(count),
            "valid_coverage_inside_parent_percent": None,
            "raw_response_code": "<MISSING>" if pd.isna(code) else code,
            "raw_code_frequency": int(count),
        })

# ------------------------------------------------------------
# 4. fin24a and fin24b distributions by fin24 parent category
# ------------------------------------------------------------
fin24_values = numeric("fin24")
fin24_groups = {
    "fin24=1..6 reported main source": fin24_values.isin([1, 2, 3, 4, 5, 6]),
    "fin24=7 unable to obtain funds": fin24_values.eq(7),
    "fin24=8 or 9 DK/refused": fin24_values.isin([8, 9]),
    "fin24 missing/other": fin24_values.isna() | ~fin24_values.isin(range(1, 10)),
}

for child in ["fin24a", "fin24b"]:
    child_values = numeric(child)
    for group_label, mask in fin24_groups.items():
        counts = child_values[mask].value_counts(dropna=False).sort_index(
            key=lambda s: s.astype(str)
        )
        for code, count in counts.items():
            fin24_rows.append({
                "child_variable": child,
                "fin24_parent_group": group_label,
                "parent_group_n": int(mask.sum()),
                "child_response_code": "<MISSING>" if pd.isna(code) else code,
                "frequency": int(count),
                "percent_within_parent_group": round(
                    count / mask.sum() * 100, 3
                ) if mask.sum() else None,
            })

# ------------------------------------------------------------
# 5. Country-level routing coverage for key variables
# ------------------------------------------------------------
if "economy" in df.columns:
    economy_parent_specs = {
        "con19": ("con18=1", yes("con18")),
        "con22": ("con21=1", yes("con21")),
        "con23": ("con1=1", yes("con1")),
        "fin24a": ("fin24=1..6", fin24_values.isin([1,2,3,4,5,6])),
        "fin24b": ("all respondents", pd.Series(True, index=df.index)),
        "fin26a": ("account=1", yes("account")),
        "fin26b": ("account=1", yes("account")),
    }
    for child, (parent_label, parent_mask) in economy_parent_specs.items():
        child_values = numeric(child)
        valid = child_values.notna()
        if child in ["con19", "con22", "con23"]:
            valid &= ~child_values.isin([8, 9])
        elif child in ["fin24a"]:
            valid &= ~child_values.isin([4, 5])
        elif child in ["fin24b"]:
            valid &= ~child_values.isin([5, 6])
        elif child in ["fin26a", "fin26b"]:
            valid &= ~child_values.isin([3, 4])

        temp = pd.DataFrame({
            "economy": df["economy"],
            "eligible": parent_mask,
            "valid_child_if_eligible": valid & parent_mask,
        })
        grouped = temp.groupby("economy", dropna=False).agg(
            economy_respondents=("eligible", "size"),
            eligible_n=("eligible", "sum"),
            valid_child_n=("valid_child_if_eligible", lambda x: int(x.sum())),
        ).reset_index()
        grouped["child_variable"] = child
        grouped["parent_rule"] = parent_label
        grouped["valid_coverage_among_eligible_percent"] = (
            grouped["valid_child_n"] / grouped["eligible_n"] * 100
        ).round(3)
        economy_rows.append(grouped)

# ------------------------------------------------------------
# 6. Save
# ------------------------------------------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)

pd.DataFrame(routing_rows).to_csv(OUT_ROUTING, index=False, encoding="utf-8-sig")
pd.DataFrame(account_rows).to_csv(OUT_ACCOUNT, index=False, encoding="utf-8-sig")
pd.DataFrame(phone_rows).to_csv(OUT_PHONE, index=False, encoding="utf-8-sig")
pd.DataFrame(fin24_rows).to_csv(OUT_FIN24, index=False, encoding="utf-8-sig")

if economy_rows:
    pd.concat(economy_rows, ignore_index=True).to_csv(
        OUT_ECONOMY, index=False, encoding="utf-8-sig"
    )
else:
    pd.DataFrame().to_csv(OUT_ECONOMY, index=False, encoding="utf-8-sig")

print("\nSTAGE 2M CODEBOOK-TO-DATA RECONCILIATION COMPLETED")
print(f"Raw rows audited: {n:,}")
print("Generated:")
for p in [OUT_ROUTING, OUT_ACCOUNT, OUT_PHONE, OUT_FIN24, OUT_ECONOMY]:
    print(p)
print("\nNo row selection, recoding, imputation, scoring, or clustering was performed.")
print("Use these diagnostics to resolve routing discrepancies before final feature selection.")
