from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.cwd()

RAW_FILE = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
OUT_DIR = ROOT / "outputs/financial_inclusion/reports/05_conditional_feature_expansion"

OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_FILE, low_memory=False)

ID = "wpid_random"

# Confirm the source data before analysing eligibility.
assert ID in df.columns, f"Missing ID column: {ID}"
assert df[ID].notna().all(), "Missing respondent IDs found."
assert df[ID].is_unique, "Duplicate respondent IDs found."

def eligible_phone(d):
    return d["con1"].eq(1)

def eligible_account(d):
    return d["account_fin"].eq(1) | d["account_mob"].eq(1)

def eligible_fin24a(d):
    # fin24 codes 1-6 represent a reported possible source.
    # Code 7 means the respondent could not come up with the money.
    return d["fin24"].isin([1, 2, 3, 4, 5, 6])

RULES = [
    ("con9", eligible_phone, "con1 = 1", "Mobile phone owner"),
    ("con10", lambda d: d["con9"].eq(2), "con9 = 2", "Basic text phone owner"),
    ("con11", eligible_phone, "con1 = 1", "Mobile phone owner"),
    ("con12", eligible_phone, "con1 = 1", "Mobile phone owner"),
    ("con14", eligible_phone, "con1 = 1", "Mobile phone owner"),
    ("con15", lambda d: d["con14"].eq(1), "con14 = 1", "Respondent can read a text message"),
    ("con16", lambda d: d["con14"].eq(1), "con14 = 1", "Respondent can read a text message"),
    ("con18", eligible_phone, "con1 = 1", "Mobile phone owner"),
    ("con19", lambda d: d["con18"].eq(1), "con18 = 1", "Phone has PIN/password/fingerprint lock"),
    ("con20", eligible_phone, "con1 = 1", "Mobile phone owner"),
    ("con21", eligible_phone, "con1 = 1", "Mobile phone owner"),
    ("con22", lambda d: d["con21"].eq(1), "con21 = 1", "Received scam call/text"),
    ("con23", eligible_phone, "con1 = 1", "Mobile phone owner"),
    ("fin25e1", eligible_account, "account_fin = 1 OR account_mob = 1", "Bank or mobile money account"),
    ("fin25e2", eligible_account, "account_fin = 1 OR account_mob = 1", "Bank or mobile money account"),
    ("fin25e3", lambda d: d["fin25e2"].eq(1), "fin25e2 = 1", "Made digital in-store payment"),
    ("fin25e4", lambda d: d["fin25e2"].eq(2), "fin25e2 = 2", "Did not make digital in-store payment"),
    ("fin26a", eligible_account, "account_fin = 1 OR account_mob = 1", "Bank or mobile money account"),
    ("fin26b", eligible_account, "account_fin = 1 OR account_mob = 1", "Bank or mobile money account"),
    ("fin24a", eligible_fin24a, "fin24 in 1-6", "Reported a possible main source of emergency funds"),
]

rows = []

for variable, eligibility_function, rule_text, explanation in RULES:
    if variable not in df.columns:
        rows.append({
            "variable": variable,
            "eligibility_rule": rule_text,
            "eligibility_description": explanation,
            "eligible_count": np.nan,
            "observed_count": np.nan,
            "missing_among_eligible": np.nan,
            "coverage_among_eligible_pct": np.nan,
            "ineligible_count": np.nan,
            "observed_among_ineligible": np.nan,
            "status": "VARIABLE_NOT_FOUND"
        })
        continue

    eligible = eligibility_function(df).fillna(False)
    eligible_count = int(eligible.sum())

    observed = df[variable].notna()
    observed_eligible = int((eligible & observed).sum())
    missing_eligible = int((eligible & ~observed).sum())
    ineligible_count = int((~eligible).sum())
    observed_ineligible = int((~eligible & observed).sum())

    coverage = (
        observed_eligible / eligible_count * 100
        if eligible_count else np.nan
    )

    rows.append({
        "variable": variable,
        "eligibility_rule": rule_text,
        "eligibility_description": explanation,
        "eligible_count": eligible_count,
        "observed_count": observed_eligible,
        "missing_among_eligible": missing_eligible,
        "coverage_among_eligible_pct": round(coverage, 3) if pd.notna(coverage) else np.nan,
        "ineligible_count": ineligible_count,
        "observed_among_ineligible": observed_ineligible,
        "status": "REVIEW_CODEBOOK_AND_ROUTING"
    })

result = pd.DataFrame(rows)
result.to_csv(OUT_DIR / "06_conditional_eligibility_audit.csv", index=False)

# Detailed response distributions among eligible respondents.
freq_rows = []

for variable, eligibility_function, rule_text, explanation in RULES:
    if variable not in df.columns:
        continue

    eligible = eligibility_function(df).fillna(False)
    subset = df.loc[eligible, variable]

    counts = subset.value_counts(dropna=False)

    for value, count in counts.items():
        freq_rows.append({
            "variable": variable,
            "eligibility_rule": rule_text,
            "response_value": "<MISSING>" if pd.isna(value) else str(value),
            "frequency_among_eligible": int(count),
            "percentage_among_eligible": round(count / len(subset) * 100, 3)
            if len(subset) else np.nan
        })

pd.DataFrame(freq_rows).to_csv(
    OUT_DIR / "07_conditional_response_frequencies.csv",
    index=False
)

print("\nCONDITIONAL ELIGIBILITY AUDIT COMPLETED")
print(result.to_string(index=False))
print("\nFiles created:")
print("06_conditional_eligibility_audit.csv")
print("07_conditional_response_frequencies.csv")
print("\nNo scores, clustering, or model training were performed.")
print("Eligibility rules are provisional and must be checked against the official codebook.")
