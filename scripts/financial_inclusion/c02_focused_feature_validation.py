from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

RAW = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
OUT = ROOT / "outputs/financial_inclusion/reports/05_conditional_feature_expansion"

df = pd.read_csv(RAW, low_memory=False)

# Focused shortlist. These are candidates, not approved features.
SHORTLIST = {
    "Connectivity": [
        "con1", "internet_use", "con9", "con12"
    ],
    "Financial Access": [
        "account_fin", "account_mob"
    ],
    "Digital Financial Usage": [
        "anydigpayment", "merchantpay_dig",
        "fin26a", "fin26b", "fin28", "fin29"
    ],
    "Digital Safety": [
        "con18", "con19", "con21", "con22", "con23"
    ],
    "Financial Resilience": [
        "saved", "fin24a", "fin24b", "fin19"
    ]
}

rows = []
frequency_rows = []

for dimension, variables in SHORTLIST.items():
    for variable in variables:

        if variable not in df.columns:
            continue

        s = df[variable]

        rows.append({
            "dimension": dimension,
            "variable": variable,
            "non_missing": int(s.notna().sum()),
            "missing": int(s.isna().sum()),
            "missing_percent": round(s.isna().mean() * 100, 3),
            "unique_values": int(s.nunique(dropna=True)),
            "observed_codes": " | ".join(
                map(str, sorted(s.dropna().unique().tolist(), key=str))
            ),
            "codebook_definition_verified": "PENDING",
            "eligibility_verified": "PENDING",
            "redundancy_review": "PENDING",
            "final_decision": "PENDING"
        })

        counts = s.value_counts(dropna=False)

        for value, count in counts.items():
            frequency_rows.append({
                "dimension": dimension,
                "variable": variable,
                "response_code": "<MISSING>" if pd.isna(value) else str(value),
                "frequency": int(count),
                "percentage": round(count / len(df) * 100, 3)
            })

pd.DataFrame(rows).to_csv(
    OUT / "26_focused_feature_validation.csv",
    index=False
)

pd.DataFrame(frequency_rows).to_csv(
    OUT / "27_focused_feature_response_codes.csv",
    index=False
)

print("\nFOCUSED FEATURE VALIDATION COMPLETED")
print("Created:")
print("26_focused_feature_validation.csv")
print("27_focused_feature_response_codes.csv")
print("\nNo scores or models calculated.")
print("No baseline files changed.")
