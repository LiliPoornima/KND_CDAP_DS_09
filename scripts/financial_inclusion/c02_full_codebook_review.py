from pathlib import Path
import re
import pandas as pd
from pypdf import PdfReader

ROOT = Path.cwd()

RAW_FILE = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
PDF_FILE = ROOT / "docs/research/references/codebook_microdata_2025.pdf"
OUT_DIR = ROOT / "outputs/financial_inclusion/reports/05_conditional_feature_expansion"

OUT_DIR.mkdir(parents=True, exist_ok=True)

if not RAW_FILE.exists():
    raise FileNotFoundError(RAW_FILE)

if not PDF_FILE.exists():
    raise FileNotFoundError(PDF_FILE)

df = pd.read_csv(RAW_FILE, low_memory=False)

# Identify all con/fin variables plus important non-prefixed indicators.
variables = [
    c for c in df.columns
    if c.lower().startswith(("con", "fin"))
]

variables += [
    c for c in [
        "internet_use", "account", "account_fin",
        "account_mob", "dig_account", "anydigpayment",
        "merchantpay_dig", "saved", "borrowed"
    ]
    if c in df.columns
]

variables = sorted(set(variables))

print(f"Variables to investigate: {len(variables)}")

reader = PdfReader(str(PDF_FILE))

pages = []
for page_no, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""
    pages.append((page_no, text))

rows = []

for variable in variables:
    matches = []

    # Match variable names without accidentally matching longer names.
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_]){re.escape(variable)}(?![A-Za-z0-9_])",
        re.IGNORECASE
    )

    for page_no, text in pages:
        for match in pattern.finditer(text):
            start = max(0, match.start() - 500)
            end = min(len(text), match.end() + 1400)

            excerpt = re.sub(r"\s+", " ", text[start:end]).strip()

            matches.append((page_no, excerpt))

    if not matches:
        rows.append({
            "variable": variable,
            "codebook_page": "",
            "codebook_excerpt": "",
            "verification_status": "NOT_FOUND_IN_PDF_TEXT"
        })
    else:
        for page_no, excerpt in matches:
            rows.append({
                "variable": variable,
                "codebook_page": page_no,
                "codebook_excerpt": excerpt,
                "verification_status": "MANUAL_REVIEW_REQUIRED"
            })

evidence = pd.DataFrame(rows)

evidence.to_csv(
    OUT_DIR / "16_full_codebook_variable_evidence.csv",
    index=False
)

# Create a review sheet with raw-data information.
review = []

for variable in variables:
    series = df[variable]

    review.append({
        "variable": variable,
        "non_missing_count": int(series.notna().sum()),
        "missing_count": int(series.isna().sum()),
        "missing_percent": round(series.isna().mean() * 100, 3),
        "unique_values": int(series.nunique(dropna=True)),
        "observed_values": " | ".join(
            map(str, sorted(series.dropna().unique().tolist(), key=str))
        ),
        "codebook_definition": "",
        "question_eligibility": "",
        "parent_question": "",
        "proposed_dimension": "",
        "financial_inclusion_relevance": "",
        "redundancy_or_overlap": "",
        "review_decision": "PENDING"
    })

pd.DataFrame(review).to_csv(
    OUT_DIR / "17_full_variable_semantic_review_template.csv",
    index=False
)

print("\nFULL CODEBOOK EXTRACTION COMPLETED")
print("Variables examined:", len(variables))
print("PDF pages:", len(pages))
print("Created:")
print("16_full_codebook_variable_evidence.csv")
print("17_full_variable_semantic_review_template.csv")
print("\nNo features approved.")
print("No scores or models created.")
