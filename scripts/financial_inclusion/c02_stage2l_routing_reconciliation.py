"""
C02 Experiment 2 - Stage 2L: Routing reconciliation audit

Purpose:
- Recheck questionnaire routing for selected candidate variables.
- Compare alternative parent definitions where the prior audit used a proxy.
- Identify response patterns that need codebook/data reconciliation.
- Do not approve features automatically.
- Do not create a cohort, recode, impute, score, or cluster.

Run from repository root:
python scripts/financial_inclusion/c02_stage2l_routing_reconciliation.py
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

OUT_SUMMARY = OUT_DIR / "35_routing_reconciliation_summary.csv"
OUT_PHONE = OUT_DIR / "36_phone_variable_routing_patterns.csv"
OUT_ACCOUNT = OUT_DIR / "37_account_eligibility_comparison.csv"
OUT_FIN24 = OUT_DIR / "38_fin24_routing_reconciliation.csv"
OUT_FLAGS = OUT_DIR / "39_routing_discrepancy_flags.csv"

if not RAW_FILE.exists():
    raise FileNotFoundError(f"Raw dataset not found: {RAW_FILE}")

df = pd.read_csv(RAW_FILE, low_memory=False)
n = len(df)

def num(col):
    if col not in df.columns:
        raise KeyError(f"Required column '{col}' is missing.")
    return pd.to_numeric(df[col], errors="coerce")

def yes(col):
    return num(col).eq(1)

def response_stats(variable, eligible_mask, proposed_rule):
    values = num(variable)
    # Variable-specific DK/refused codes
    special = {
        "con9": ([8], [9]),
        "con12": ([8], [9]),
        "con18": ([8], [9]),
        "con19": ([8], [9]),
        "con21": ([8], [9]),
        "con22": ([8], [9]),
        "con23": ([8], [9]),
        "fin26a": ([3], [4]),
        "fin26b": ([3], [4]),
        "fin28": ([3], [4]),
        "fin29": ([3], [4]),
        "fin24a": ([4], [5]),
        "fin24b": ([5], [6]),
    }
    dk_codes, refused_codes = special.get(variable, ([], []))
    dk = values.isin(dk_codes)
    refused = values.isin(refused_codes)
    valid = values.notna() & ~dk & ~refused

    eligible_n = int(eligible_mask.sum())
    valid_n = int((eligible_mask & valid).sum())
    dk_n = int((eligible_mask & dk).sum())
    refused_n = int((eligible_mask & refused).sum())
    blank_n = int((eligible_mask & values.isna()).sum())
    outside_valid_n = int((~eligible_mask & valid).sum())
    coverage = valid_n / eligible_n * 100 if eligible_n else None

    return {
        "variable": variable,
        "eligibility_rule_tested": proposed_rule,
        "eligible_n": eligible_n,
        "valid_response_n_within_eligible": valid_n,
        "valid_coverage_percent_within_eligible": round(coverage, 3) if coverage is not None else None,
        "dk_n_within_eligible": dk_n,
        "refused_n_within_eligible": refused_n,
        "blank_n_within_eligible": blank_n,
        "valid_responses_outside_eligible_n": outside_valid_n,
    }

summary_rows = []
phone_rows = []
account_rows = []
fin24_rows = []
flags = []

# -------------------------------------------------------------
# A. PHONE-RELATED VARIABLES
# -------------------------------------------------------------
phone_variables = ["con9", "con12", "con18", "con19", "con21", "con22", "con23"]

# Questionnaire notes indicate phone-owner universes for most of these.
# con22 is a follow-up for scam-contact recipients.
phone_eligibility = {
    "con9": ("con1 = 1 (mobile phone owner)", yes("con1")),
    "con12": ("con1 = 1 (mobile phone owner)", yes("con1")),
    "con18": ("con1 = 1 (mobile phone owner)", yes("con1")),
    "con19": ("con1 = 1 (mobile phone owner)", yes("con1")),
    "con21": ("con1 = 1 (mobile phone owner)", yes("con1")),
    "con22": ("con21 = 1 (received scam contact)", yes("con21")),
    "con23": ("con1 = 1 (mobile phone owner)", yes("con1")),
}

for variable in phone_variables:
    if variable not in df.columns:
        continue

    rule, mask = phone_eligibility[variable]
    result = response_stats(variable, mask, rule)
    summary_rows.append(result)

    # Compare row-level response presence with the parent condition.
    values = num(variable)
    observed = values.notna()
    phone_rows.append({
        "variable": variable,
        "con1_yes_n": int(yes("con1").sum()),
        "variable_nonmissing_n": int(observed.sum()),
        "nonmissing_among_con1_yes_n": int((observed & yes("con1")).sum()),
        "missing_among_con1_yes_n": int((~observed & yes("con1")).sum()),
        "nonmissing_when_con1_not_yes_n": int((observed & ~yes("con1")).sum()),
        "con18_yes_n": int(yes("con18").sum()) if "con18" in df.columns else None,
        "con21_yes_n": int(yes("con21").sum()) if "con21" in df.columns else None,
        "note": "Coverage pattern is diagnostic; codebook universe must still be reconciled."
    })

# Specific con19 comparison: phone-owner vs phone-lock-holder.
if "con19" in df.columns and "con18" in df.columns:
    summary_rows.append(
        response_stats(
            "con19",
            yes("con18"),
            "Alternative diagnostic only: con18 = 1 (phone lock holder)"
        )
    )
    flags.append({
        "variable": "con19",
        "issue": "Compare codebook phone-owner universe with observed alignment to con18=1.",
        "evidence": (
            "Previous audit found 39,010 nonmissing con19 responses and "
            "39,010 respondents with con18=1. Investigate whether this is "
            "actual routing, a questionnaire note placement issue, or another design condition."
        ),
        "action": "Do not finalize con19 eligibility until checked."
    })

# -------------------------------------------------------------
# B. ACCOUNT ELIGIBILITY FOR fin26a / fin26b
# -------------------------------------------------------------
# Codebook describes bank OR mobile money account holders.
account_conditions = {
    "account = 1 (previous proxy)": yes("account"),
    "account_fin = 1": yes("account_fin"),
    "account_mob = 1": yes("account_mob"),
    "account_fin = 1 OR account_mob = 1": (
        yes("account_fin") | yes("account_mob")
    ),
}

for parent_label, mask in account_conditions.items():
    for variable in ["fin26a", "fin26b"]:
        if variable not in df.columns:
            continue
        result = response_stats(variable, mask, parent_label)
        account_rows.append(result)

# Identify child responses outside combined account condition.
combined_account = yes("account_fin") | yes("account_mob")
for variable in ["fin26a", "fin26b"]:
    if variable in df.columns:
        observed = num(variable).notna()
        outside = int((observed & ~combined_account).sum())
        flags.append({
            "variable": variable,
            "issue": "Check bank-or-mobile-account eligibility.",
            "evidence": f"{outside} nonmissing responses occur outside account_fin=1 OR account_mob=1.",
            "action": "Inspect account variable construction and exact source-question routing."
        })

# -------------------------------------------------------------
# C. FIN24 ROUTING
# -------------------------------------------------------------
# Codebook: fin24 categories 1-6 are reported main sources;
# 7 unable to obtain funds; 8 DK; 9 refused.
fin24_main_source = num("fin24").isin([1, 2, 3, 4, 5, 6])

for variable in ["fin24a", "fin24b"]:
    if variable not in df.columns:
        continue

    # Compare unrestricted universe with main-source universe.
    summary_rows.append(
        response_stats(
            variable,
            pd.Series(True, index=df.index),
            "All respondents (unrestricted diagnostic)"
        )
    )
    summary_rows.append(
        response_stats(
            variable,
            fin24_main_source,
            "fin24 in 1..6 (reported main source)"
        )
    )

    values = num(variable)
    fin24_rows.append({
        "variable": variable,
        "fin24_main_source_n": int(fin24_main_source.sum()),
        "variable_nonmissing_n": int(values.notna().sum()),
        "nonmissing_when_fin24_1_to_6_n": int((values.notna() & fin24_main_source).sum()),
        "nonmissing_when_fin24_not_1_to_6_n": int((values.notna() & ~fin24_main_source).sum()),
        "missing_when_fin24_1_to_6_n": int((~values.notna() & fin24_main_source).sum()),
        "note": (
            "fin24b is explicitly conditional on reporting a main source. "
            "fin24a routing must be verified separately; do not automatically "
            "apply fin24 eligibility to fin24a."
        )
    })

flags.append({
    "variable": "fin24a",
    "issue": "Do not assume fin24a has the same routing as fin24b.",
    "evidence": "The codebook explicitly states the fin24b condition; fin24a requires separate interpretation.",
    "action": "Verify questionnaire skip logic before setting fin24a structural missingness."
})
flags.append({
    "variable": "fin24b",
    "issue": "Previous audit treated all respondents as eligible.",
    "evidence": "Codebook states fin24b is asked only of respondents who reported a main source of emergency funds.",
    "action": "Use fin24 in 1..6 as a routing hypothesis and inspect observed responses outside it."
})

# -------------------------------------------------------------
# D. REMITTANCE PARENT CHECKS
# -------------------------------------------------------------
for child, parent in [("fin28", "fh1"), ("fin29", "fh2")]:
    if child in df.columns and parent in df.columns:
        parent_yes = yes(parent)
        summary_rows.append(
            response_stats(child, parent_yes, f"{parent} = 1")
        )
        outside = int((num(child).notna() & ~parent_yes).sum())
        flags.append({
            "variable": child,
            "issue": f"Check remittance parent {parent}.",
            "evidence": f"{outside} nonmissing child responses outside {parent}=1.",
            "action": "Confirm parent variable and routing; retain as subgroup feature if verified."
        })

# -------------------------------------------------------------
# E. SAVE REPORTS
# -------------------------------------------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)

pd.DataFrame(summary_rows).to_csv(
    OUT_SUMMARY, index=False, encoding="utf-8-sig"
)
pd.DataFrame(phone_rows).to_csv(
    OUT_PHONE, index=False, encoding="utf-8-sig"
)
pd.DataFrame(account_rows).to_csv(
    OUT_ACCOUNT, index=False, encoding="utf-8-sig"
)
pd.DataFrame(fin24_rows).to_csv(
    OUT_FIN24, index=False, encoding="utf-8-sig"
)
pd.DataFrame(flags).to_csv(
    OUT_FLAGS, index=False, encoding="utf-8-sig"
)

print("\nSTAGE 2L ROUTING RECONCILIATION COMPLETED")
print(f"Raw rows audited: {n:,}")
print("\nGenerated files:")
for p in [OUT_SUMMARY, OUT_PHONE, OUT_ACCOUNT, OUT_FIN24, OUT_FLAGS]:
    print(p)

print("\nNo cohort was created; no rows were removed.")
print("No recoding, imputation, scoring, or clustering was performed.")
print("Review routing discrepancies before final feature approval.")
