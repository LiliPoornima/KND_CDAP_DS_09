from pathlib import Path
import re
import pandas as pd
import numpy as np
from pypdf import PdfReader

# ============================================================
# C02 STAGE 2 - VARIABLE INVENTORY AND SCREENING AUDIT
# This script does NOT calculate dimension scores or train models.
# ============================================================

ROOT = Path.cwd()

RAW_FILE = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
CODEBOOK_FILE = ROOT / "docs/research/references/codebook_microdata_2025.pdf"
OUT_DIR = ROOT / "outputs/financial_inclusion/reports/05_conditional_feature_expansion"

OUT_DIR.mkdir(parents=True, exist_ok=True)

ID_COL = "wpid_random"

# Candidate variables are screening candidates only.
# Their inclusion here does not mean they are approved features.
CANDIDATES = {
    "connectivity": [
        "internet_use", "con1",
        "con2a", "con2b", "con2c", "con2d", "con2e", "con2f", "con2g",
        "con3", "con4", "con5", "con6", "con7", "con8",
        "con9", "con10", "con11", "con12", "con13",
        "con14", "con15", "con16", "con17",
        "con24", "con25", "con26", "con27", "con28", "con29"
    ],
    "financial_access": [
        "account_fin", "account_mob", "account", "dig_account",
        "fin2", "fin3", "fin4", "fin5", "fin6", "fin7",
        "fin8", "fin9a", "fin9b", "fin10"
    ],
    "digital_financial_usage": [
        "anydigpayment", "merchantpay_dig", "pay_utilities",
        "receive_wages", "receive_transfers", "receive_pensions",
        "receive_agriculture", "domestic_remittances",
        "fin25e1", "fin25e2", "fin25e3", "fin25e4",
        "fin26a", "fin26b", "fin27", "fin28", "fin29",
        "fin30", "fin31a", "fin31b", "fin31c", "fin31d",
        "fin32", "fin33", "fin34a", "fin34b", "fin34c", "fin34d",
        "fin35", "fin36", "fin36a", "fin37", "fin38",
        "fin39a", "fin39b", "fin39c", "fin39d",
        "fin40", "fin41", "fin41a", "fin42",
        "fin43a", "fin43b", "fin43c", "fin43d",
        "fin44", "fin45"
    ],
    "digital_safety": [
        "con18", "con19", "con20", "con21", "con22", "con23",
        "con30a", "con30b", "con30c", "con30d",
        "con30e", "con30f", "con30g", "con30h",
        "con31a", "con31b", "con31c", "con31d",
        "con31e", "con31f", "con31g", "con31h",
        "con32"
    ],
    "financial_resilience": [
        "saved", "borrowed", "fin17a", "fin17b", "fin17c",
        "fin17d", "fin17e", "fin17f", "fin18", "fin19",
        "fin20", "fin21", "fin22a", "fin22a_1",
        "fin22b", "fin22c", "fin22d", "fin22e",
        "fin22f", "fin22g", "fin22h",
        "fin23", "fin24", "fin24a", "fin24b",
        "fin24c", "fin24d1", "fin24d2", "fin24d3"
    ]
}

# ------------------------------------------------------------
# 1. Check input files
# ------------------------------------------------------------

if not RAW_FILE.exists():
    raise FileNotFoundError(f"Raw dataset not found: {RAW_FILE}")

if not CODEBOOK_FILE.exists():
    raise FileNotFoundError(f"Codebook not found: {CODEBOOK_FILE}")

print("Reading original dataset...")
df = pd.read_csv(RAW_FILE, low_memory=False)

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns):,}")

# ------------------------------------------------------------
# 2. Dataset integrity checks
# ------------------------------------------------------------

integrity = []

integrity.append({
    "check": "row_count",
    "result": len(df),
    "status": "INFO"
})
integrity.append({
    "check": "column_count",
    "result": len(df.columns),
    "status": "INFO"
})
integrity.append({
    "check": "respondent_id_column_exists",
    "result": ID_COL in df.columns,
    "status": "PASS" if ID_COL in df.columns else "FAIL"
})

if ID_COL in df.columns:
    integrity.extend([
        {
            "check": "respondent_id_missing",
            "result": int(df[ID_COL].isna().sum()),
            "status": "PASS" if df[ID_COL].isna().sum() == 0 else "REVIEW"
        },
        {
            "check": "respondent_id_unique",
            "result": bool(df[ID_COL].is_unique),
            "status": "PASS" if df[ID_COL].is_unique else "FAIL"
        },
        {
            "check": "duplicate_respondent_ids",
            "result": int(df[ID_COL].duplicated().sum()),
            "status": "PASS" if not df[ID_COL].duplicated().any() else "FAIL"
        }
    ])

integrity_df = pd.DataFrame(integrity)
integrity_df.to_csv(OUT_DIR / "01_dataset_integrity.csv", index=False)

# ------------------------------------------------------------
# 3. Build candidate variable inventory
# ------------------------------------------------------------

candidate_rows = []

for dimension, variables in CANDIDATES.items():
    for variable in variables:
        exists = variable in df.columns

        candidate_rows.append({
            "dimension_candidate": dimension,
            "variable": variable,
            "present_in_raw_dataset": exists,
            "non_missing_count": int(df[variable].notna().sum()) if exists else np.nan,
            "missing_count": int(df[variable].isna().sum()) if exists else np.nan,
            "missing_percent": round(df[variable].isna().mean() * 100, 3) if exists else np.nan,
            "unique_non_missing_values": int(df[variable].nunique(dropna=True)) if exists else np.nan,
            "observed_values": (
                " | ".join(map(str, sorted(df[variable].dropna().unique().tolist(), key=str)))
                if exists else ""
            ),
            "review_status": "SCREENING_ONLY" if exists else "NOT_FOUND"
        })

candidate_df = pd.DataFrame(candidate_rows)
candidate_df.to_csv(OUT_DIR / "02_candidate_variable_inventory.csv", index=False)

# ------------------------------------------------------------
# 4. Response frequencies for all present candidates
# ------------------------------------------------------------

frequency_rows = []

present_candidates = candidate_df.loc[
    candidate_df["present_in_raw_dataset"], "variable"
].drop_duplicates().tolist()

for variable in present_candidates:
    counts = df[variable].value_counts(dropna=False)

    for value, count in counts.items():
        frequency_rows.append({
            "variable": variable,
            "response_value": "<MISSING>" if pd.isna(value) else str(value),
            "frequency": int(count),
            "percentage_of_all_respondents": round(count / len(df) * 100, 4)
        })

frequency_df = pd.DataFrame(frequency_rows)
frequency_df.to_csv(OUT_DIR / "03_candidate_response_frequencies.csv", index=False)

# ------------------------------------------------------------
# 5. Codebook extraction
# ------------------------------------------------------------

print("Extracting codebook text...")
reader = PdfReader(str(CODEBOOK_FILE))

pages = []
for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""
    pages.append((page_number, text))

all_codebook_text = "\n".join(text for _, text in pages)

# Search for candidate variable mentions and save surrounding evidence.
codebook_rows = []

for variable in present_candidates:
    matches = []

    for page_number, page_text in pages:
        for match in re.finditer(rf"\b{re.escape(variable)}\b", page_text, flags=re.IGNORECASE):
            start = max(0, match.start() - 350)
            end = min(len(page_text), match.end() + 900)
            excerpt = re.sub(r"\s+", " ", page_text[start:end]).strip()

            matches.append({
                "page": page_number,
                "excerpt": excerpt
            })

    if not matches:
        codebook_rows.append({
            "variable": variable,
            "codebook_page": "",
            "codebook_excerpt": "",
            "verification_status": "NOT_FOUND_IN_EXTRACTED_TEXT"
        })
    else:
        for item in matches:
            codebook_rows.append({
                "variable": variable,
                "codebook_page": item["page"],
                "codebook_excerpt": item["excerpt"],
                "verification_status": "MANUAL_REVIEW_REQUIRED"
            })

codebook_df = pd.DataFrame(codebook_rows)
codebook_df.to_csv(OUT_DIR / "04_codebook_evidence_for_candidates.csv", index=False)

# Also save all extracted PDF text for manual searching.
(OUT_DIR / "04_codebook_extracted_text.txt").write_text(
    all_codebook_text, encoding="utf-8"
)

# ------------------------------------------------------------
# 6. Summary by dimension
# ------------------------------------------------------------

summary = (
    candidate_df.groupby("dimension_candidate")
    .agg(
        candidates_listed=("variable", "count"),
        candidates_found=("present_in_raw_dataset", "sum")
    )
    .reset_index()
)

summary["candidates_not_found"] = (
    summary["candidates_listed"] - summary["candidates_found"]
)

summary.to_csv(OUT_DIR / "05_dimension_candidate_summary.csv", index=False)

# ------------------------------------------------------------
# 7. Run summary
# ------------------------------------------------------------

print("\nAUDIT INVENTORY COMPLETED")
print(f"Output directory: {OUT_DIR}")
print("\nFiles created:")
for file in sorted(OUT_DIR.glob("0*.csv")):
    print(" -", file.name)
print(" - 04_codebook_extracted_text.txt")

print("\nIMPORTANT:")
print("These are candidate screening results only.")
print("No variables have been approved.")
print("No dimension scores have been calculated.")
print("No rows have been removed.")
print("No clustering or model training has been performed.")
