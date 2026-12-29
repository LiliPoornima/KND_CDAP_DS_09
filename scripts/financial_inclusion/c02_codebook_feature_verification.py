from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

RAW = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
OUT = ROOT / "outputs/financial_inclusion/reports/05_conditional_feature_expansion"

REGISTER = OUT / "18_expanded_feature_selection_register.csv"
EVIDENCE = OUT / "16_full_codebook_variable_evidence.csv"

df = pd.read_csv(RAW, low_memory=False)
register = pd.read_csv(REGISTER)
evidence = pd.read_csv(EVIDENCE)

required = ["variable", "codebook_page", "codebook_excerpt"]
missing = [c for c in required if c not in evidence.columns]

if missing:
    raise ValueError(f"Missing columns in codebook evidence: {missing}")

# Only review proposed dimension features, not reserved variables.
candidates = register[
    register["proposed_dimension"] != "Reserved"
].copy()

review_rows = []
frequency_rows = []

for _, item in candidates.iterrows():
    variable = item["variable"]

    if variable not in df.columns:
        continue

    matches = evidence[evidence["variable"] == variable].copy()

    pages = sorted(
        matches["codebook_page"].dropna().astype(str).unique().tolist()
    )

    excerpts = []
    for _, match in matches.iterrows():
        excerpt = str(match["codebook_excerpt"]).strip()
        if excerpt and excerpt not in excerpts:
            excerpts.append(excerpt)

    review_rows.append({
        "variable": variable,
        "proposed_dimension": item["proposed_dimension"],
        "initial_recommendation": item["initial_recommendation"],
        "provisional_relevance": item["financial_inclusion_relevance"],
        "raw_non_missing_count": int(df[variable].notna().sum()),
        "raw_missing_percent": round(df[variable].isna().mean() * 100, 3),
        "observed_response_codes": " | ".join(
            map(str, sorted(df[variable].dropna().unique().tolist(), key=str))
        ),
        "codebook_pages_found": " | ".join(pages),
        "codebook_evidence_count": len(excerpts),
        "codebook_evidence": "\n\n---\n\n".join(excerpts),
        "verified_definition": "",
        "verified_response_meanings": "",
        "verified_parent_question": "",
        "verified_eligibility_condition": "",
        "financial_inclusion_relevance_confirmed": "",
        "overlap_with_other_variables": "",
        "review_decision": "PENDING"
    })

    counts = df[variable].value_counts(dropna=False)

    for value, count in counts.items():
        frequency_rows.append({
            "variable": variable,
            "dimension": item["proposed_dimension"],
            "response_code": "<MISSING>" if pd.isna(value) else str(value),
            "frequency": int(count),
            "percentage_all_respondents": round(count / len(df) * 100, 3)
        })

review_df = pd.DataFrame(review_rows)

review_df.to_csv(
    OUT / "21_codebook_feature_verification_queue.csv",
    index=False
)

pd.DataFrame(frequency_rows).to_csv(
    OUT / "22_feature_response_code_frequencies.csv",
    index=False
)

print("\nSTAGE 2G REVIEW QUEUE CREATED")
print("Candidate variables:", len(review_df))
print("Variables with codebook evidence:",
      (review_df["codebook_evidence_count"] > 0).sum())
print("Variables without extracted evidence:",
      (review_df["codebook_evidence_count"] == 0).sum())

print("\nCreated:")
print("21_codebook_feature_verification_queue.csv")
print("22_feature_response_code_frequencies.csv")

print("\nNo feature decisions were automatically approved.")
print("No scores or models were calculated.")
