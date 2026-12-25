
from pathlib import Path
import json
from datetime import datetime, timezone

import pandas as pd


# ---------------------------------------------------------
# Stage 2O-L: Verified Feature Dictionary
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "financial_inclusion"
    / "raw"
    / "findex_microdata_2025_labelled_update112425.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "financial_inclusion"
    / "reports"
    / "16_verified_feature_dictionary"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Codebook-based definitions and proposed scoring interpretation.
# Scoring is NOT approved in this stage.

FEATURES = [
    {
        "variable": "con1",
        "dimension": "Connectivity",
        "definition": "Has a mobile phone used to make and receive personal calls",
        "valid_codes": [1, 2],
        "special_codes": [3, 4],
        "eligibility": "General respondent question",
        "direction": "1 indicates phone access; 2 indicates no phone",
        "scoring_note": "Potential binary access indicator",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "internet_use",
        "dimension": "Connectivity",
        "definition": "Internet use within the past three months",
        "valid_codes": [0, 1],
        "special_codes": [],
        "eligibility": "Constructed internet-use indicator",
        "direction": "1 indicates internet use",
        "scoring_note": "Confirm mapping to codebook variable 'internet'",
        "mapping_status": "PENDING_RAW_SOURCE_COLUMN_MAPPING",
    },
    {
        "variable": "con9",
        "dimension": "Connectivity",
        "definition": "Main type of phone used",
        "valid_codes": [1, 2],
        "special_codes": [8, 9],
        "eligibility": "Respondents with a mobile phone",
        "direction": "1 smartphone; 2 basic text phone",
        "scoring_note": "Potential technology-access indicator",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "con12",
        "dimension": "Connectivity",
        "definition": "Frequency of mobile phone use",
        "valid_codes": [1, 2, 3, 4, 7],
        "special_codes": [8, 9],
        "eligibility": "Respondents with a mobile phone",
        "direction": "1 daily through 7 never",
        "scoring_note": "Ordinal frequency; direction must be reversed for higher-is-better scoring",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "account",
        "dimension": "Financial Access",
        "definition": "Has a financial institution account, mobile money account, or both",
        "valid_codes": [0, 1],
        "special_codes": [],
        "eligibility": "Constructed variable",
        "direction": "1 indicates account access",
        "scoring_note": "Potential binary access indicator",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "account_mob",
        "dimension": "Financial Access",
        "definition": "Used mobile money services to pay bills or send/receive money",
        "valid_codes": [0, 1],
        "special_codes": [],
        "eligibility": "Constructed variable",
        "direction": "1 indicates mobile money account",
        "scoring_note": "Potential binary access indicator",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "fin2",
        "dimension": "Financial Access",
        "definition": "Has an ATM/debit card",
        "valid_codes": [1, 2],
        "special_codes": [3, 4],
        "eligibility": "General respondent question",
        "direction": "1 indicates card ownership",
        "scoring_note": "Potential binary access indicator",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "anydigpayment",
        "dimension": "Digital Financial Usage",
        "definition": "Made or received a digital payment",
        "valid_codes": [0, 1],
        "special_codes": [],
        "eligibility": "Constructed variable",
        "direction": "1 indicates digital payment activity",
        "scoring_note": "Potential binary usage indicator",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "pay_utilities",
        "dimension": "Digital Financial Usage",
        "definition": "Method used to pay a utility bill",
        "valid_codes": [1, 2, 3, 4],
        "special_codes": [5],
        "eligibility": "Respondents in the utility-payment question universe",
        "direction": "1 account; 2 cash only; 3 other method; 4 no utility payment",
        "scoring_note": "Categorical; distinguish digital/formal payment from cash and no payment",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "receive_wages",
        "dimension": "Digital Financial Usage",
        "definition": "Method of receiving wage payment",
        "valid_codes": [1, 2, 3, 4],
        "special_codes": [5],
        "eligibility": "Respondents in the wage-payment question universe",
        "direction": "1 account; 2 cash only; 3 other method; 4 no wage payment",
        "scoring_note": "Categorical; do not treat raw codes as an ordinal scale",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "receive_transfers",
        "dimension": "Digital Financial Usage",
        "definition": "Method of receiving government transfers",
        "valid_codes": [1, 2, 3, 4],
        "special_codes": [5],
        "eligibility": "Respondents in the government-transfer question universe",
        "direction": "1 account; 2 cash only; 3 other method; 4 no transfer",
        "scoring_note": "Categorical; do not treat raw codes as an ordinal scale",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "domestic_remittances",
        "dimension": "Digital Financial Usage",
        "definition": "Method of sending or receiving domestic remittances",
        "valid_codes": [1, 2, 3],
        "special_codes": [4],
        "eligibility": "Respondents in the domestic-remittance question universe",
        "direction": "1 account; 2 other method; 3 no domestic remittance",
        "scoring_note": "Categorical; distinguish account-based remittance from other/no activity",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "con18",
        "dimension": "Digital Safety",
        "definition": "Has a phone lock such as a PIN, password, or fingerprint",
        "valid_codes": [1, 2],
        "special_codes": [8, 9],
        "eligibility": "Respondents with a mobile phone",
        "direction": "1 indicates phone lock",
        "scoring_note": "Potential digital-protection indicator",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "con19",
        "dimension": "Digital Safety",
        "definition": "Can change phone PIN/password without help",
        "valid_codes": [1, 2],
        "special_codes": [8, 9],
        "eligibility": "Only respondents who have a phone lock",
        "direction": "1 indicates ability to change security credential",
        "scoring_note": "Conditional protection indicator; retain eligible-population rule",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "con21",
        "dimension": "Digital Safety",
        "definition": "Received a scam call/text asking for money in past 12 months",
        "valid_codes": [1, 2],
        "special_codes": [8, 9],
        "eligibility": "Respondents with a mobile phone",
        "direction": "1 indicates scam exposure",
        "scoring_note": "Risk-exposure indicator; higher exposure should not increase safety score",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "con23",
        "dimension": "Digital Safety",
        "definition": "Received unwanted or offensive messages, photos, or videos",
        "valid_codes": [1, 2],
        "special_codes": [8, 9],
        "eligibility": "Respondents with a mobile phone",
        "direction": "1 indicates unwanted/offensive content exposure",
        "scoring_note": "Risk-exposure indicator; higher exposure should not increase safety score",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "saved",
        "dimension": "Financial Resilience",
        "definition": "Personally saved or set aside money in the past year",
        "valid_codes": [0, 1],
        "special_codes": [],
        "eligibility": "Constructed variable",
        "direction": "1 indicates saving activity",
        "scoring_note": "Potential binary resilience indicator",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "fin24a",
        "dimension": "Financial Resilience",
        "definition": "Difficulty obtaining emergency funds within 30 days",
        "valid_codes": [1, 2, 3],
        "special_codes": [4, 5],
        "eligibility": "Respondents who reported a possible main source of emergency funds",
        "direction": "1 very difficult; 2 somewhat difficult; 3 no difficulty",
        "scoring_note": "Reverse-direction ordinal indicator; conditional eligibility",
        "mapping_status": "CODEBOOK_MATCHED",
    },
    {
        "variable": "fin24b",
        "dimension": "Financial Resilience",
        "definition": "How long household could cover expenses after losing main income source",
        "valid_codes": [1, 2, 3, 4],
        "special_codes": [5, 6],
        "eligibility": "General respondent question",
        "direction": "1 less than two weeks through 4 more than two months",
        "scoring_note": "Higher duration indicates stronger resilience",
        "mapping_status": "CODEBOOK_MATCHED",
    },
]


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}\n"
            "Check the project folder and raw dataset filename."
        )

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    dictionary = pd.DataFrame(FEATURES)

    dictionary["raw_column_present"] = (
        dictionary["variable"].isin(df.columns)
    )

    dictionary["approval_status"] = "PENDING_REVIEW"

    # Check observed codes without changing or recoding any values.
    audit_rows = []

    for item in FEATURES:
        variable = item["variable"]

        if variable not in df.columns:
            audit_rows.append({
                "variable": variable,
                "column_present": False,
                "observed_codes": "",
                "unexpected_codes": "",
                "missing_count": None,
                "nonmissing_count": None,
                "domain_check": "COLUMN_NOT_FOUND",
            })
            continue

        series = df[variable]
        observed = sorted(series.dropna().unique().tolist())

        expected = (
            item["valid_codes"] + item["special_codes"]
        )

        unexpected = [
            code for code in observed
            if code not in expected
        ]

        audit_rows.append({
            "variable": variable,
            "column_present": True,
            "observed_codes": json.dumps(observed),
            "unexpected_codes": json.dumps(unexpected),
            "missing_count": int(series.isna().sum()),
            "nonmissing_count": int(series.notna().sum()),
            "domain_check": (
                "PASS" if not unexpected else "REVIEW_REQUIRED"
            ),
        })

    audit = pd.DataFrame(audit_rows)

    # Dimension-level summary
    dimension_summary = (
        dictionary.groupby("dimension")
        .agg(
            feature_count=("variable", "count"),
            columns_present=("raw_column_present", "sum"),
        )
        .reset_index()
    )

    # Save outputs
    dictionary_path = OUTPUT_DIR / "170_stage2o_l_verified_feature_dictionary.csv"
    audit_path = OUTPUT_DIR / "171_stage2o_l_observed_code_domain_audit.csv"
    dimension_path = OUTPUT_DIR / "172_stage2o_l_dimension_dictionary_summary.csv"
    summary_path = OUTPUT_DIR / "173_stage2o_l_run_summary.json"
    report_path = OUTPUT_DIR / "174_stage2o_l_run_report.md"

    dictionary.to_csv(dictionary_path, index=False)
    audit.to_csv(audit_path, index=False)
    dimension_summary.to_csv(dimension_path, index=False)

    summary = {
        "stage": "2O-L",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(INPUT_FILE),
        "respondent_count": int(len(df)),
        "economy_count": int(df["economy"].nunique()),
        "candidate_feature_count": int(len(dictionary)),
        "columns_present": int(dictionary["raw_column_present"].sum()),
        "columns_missing": int((~dictionary["raw_column_present"]).sum()),
        "unexpected_code_variables": audit.loc[
            audit["domain_check"] == "REVIEW_REQUIRED",
            "variable"
        ].tolist(),
        "mapping_pending": dictionary.loc[
            dictionary["mapping_status"] ==
            "PENDING_RAW_SOURCE_COLUMN_MAPPING",
            "variable"
        ].tolist(),
        "recoding_performed": False,
        "imputation_performed": False,
        "scaling_performed": False,
        "training_performed": False,
        "raw_dataset_modified": False,
        "feature_scoring_approved": False,
        "baseline_5D_k5_modified": False,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    report = f"""# Stage 2O-L — Verified Feature Dictionary

## Scope
- Dataset rows: {len(df):,}
- Economies: {df['economy'].nunique()}
- Candidate features: {len(dictionary)}
- Columns found: {dictionary['raw_column_present'].sum()}
- Columns missing: {(~dictionary['raw_column_present']).sum()}

## Validation
- Variables with unexpected codes: {len(summary['unexpected_code_variables'])}
- Pending raw-source mapping: {summary['mapping_pending']}

## Important safeguards
- No recoding was performed.
- No imputation was performed.
- No scaling was performed.
- No model training was performed.
- No respondent records were removed.
- The original 5D_k5 baseline was not modified.
- Feature scoring has not been approved.

## Outputs
- 170_stage2o_l_verified_feature_dictionary.csv
- 171_stage2o_l_observed_code_domain_audit.csv
- 172_stage2o_l_dimension_dictionary_summary.csv
- 173_stage2o_l_run_summary.json

## Approval status
All features remain PENDING_REVIEW until definitions, routing,
special codes, direction, and scoring suitability are reviewed.
"""

    report_path.write_text(report, encoding="utf-8")

    print("\nSTAGE 2O-L COMPLETED")
    print(json.dumps(summary, indent=4))
    print(f"\nOutput folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
