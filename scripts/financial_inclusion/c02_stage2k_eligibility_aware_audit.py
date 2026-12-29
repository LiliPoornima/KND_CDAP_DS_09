"""
C02 Experiment 2 - Stage 2K: Eligibility-aware feature audit

Continues from:
- 30_missingness_profile.csv
- 31_missingness_handling_specification.csv

This script:
- Audits candidate feature coverage within proposed eligible populations.
- Reports observed response-code frequencies.
- Checks observed responses outside the proposed eligible population.
- Does NOT create a respondent cohort, select a fixed row count, impute,
  recode, score dimensions, or run clustering.

Run from repository root:
python scripts/financial_inclusion/c02_stage2k_eligibility_aware_audit.py

IMPORTANT:
Eligibility rules are audit hypotheses based on the codebook review. They
must be checked against the exact questionnaire routing and source-variable
definitions before they are used for preprocessing or final feature approval.
"""

from pathlib import Path
import pandas as pd


# ---------------------------------------------------------------------
# 1. FILE PATHS
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = (
    ROOT
    / "data"
    / "financial_inclusion"
    / "raw"
    / "findex_microdata_2025_labelled_update112425.csv"
)

REPORT_DIR = (
    ROOT
    / "outputs"
    / "financial_inclusion"
    / "reports"
    / "05_conditional_feature_expansion"
)

PROFILE_FILE = REPORT_DIR / "30_missingness_profile.csv"
SPEC_FILE = REPORT_DIR / "31_missingness_handling_specification.csv"

OUT_ELIG = REPORT_DIR / "32_eligibility_aware_coverage.csv"
OUT_CODES = REPORT_DIR / "33_observed_response_code_audit.csv"
OUT_ROUTING = REPORT_DIR / "34_parent_child_routing_checks.csv"


# ---------------------------------------------------------------------
# 2. CHECK INPUT FILES
# ---------------------------------------------------------------------

required_files = [RAW_FILE, PROFILE_FILE, SPEC_FILE]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file was not found:\n{file_path}"
        )


# ---------------------------------------------------------------------
# 3. LOAD DATA
# ---------------------------------------------------------------------

print("Loading raw dataset and previous audit outputs...")

df = pd.read_csv(RAW_FILE, low_memory=False)
profile = pd.read_csv(PROFILE_FILE)
spec = pd.read_csv(SPEC_FILE)

print(f"Raw dataset loaded: {len(df):,} rows, {len(df.columns)} columns")


# ---------------------------------------------------------------------
# 4. ELIGIBILITY HELPER FUNCTIONS
# ---------------------------------------------------------------------

# FIX: all_rows() now works with the same no-argument call used below.
def all_rows():
    return pd.Series(True, index=df.index, dtype=bool)


def equals_one(column):
    if column not in df.columns:
        raise KeyError(
            f"Parent column '{column}' is missing from the raw dataset."
        )

    return pd.to_numeric(
        df[column], errors="coerce"
    ).eq(1)


def in_values(column, allowed_values):
    if column not in df.columns:
        raise KeyError(
            f"Parent column '{column}' is missing from the raw dataset."
        )

    return pd.to_numeric(
        df[column], errors="coerce"
    ).isin(allowed_values)


# ---------------------------------------------------------------------
# 5. PROPOSED ELIGIBILITY RULES
# ---------------------------------------------------------------------

# These are used to investigate routing. They are NOT automatically
# accepted as final preprocessing rules.
eligibility = {
    "con1": (
        "All respondents",
        all_rows
    ),

    "internet_use": (
        "Constructed internet-use variable; all respondent records expected",
        all_rows
    ),

    "con9": (
        "Respondents with a mobile phone: con1 = 1",
        lambda: equals_one("con1")
    ),

    "con12": (
        "Respondents with a mobile phone: con1 = 1",
        lambda: equals_one("con1")
    ),

    "account_fin": (
        "Constructed variable; all respondent records expected",
        all_rows
    ),

    "account_mob": (
        "Constructed variable; inspect constructed-variable coverage",
        all_rows
    ),

    "anydigpayment": (
        "Constructed variable; inspect constructed-variable coverage",
        all_rows
    ),

    "merchantpay_dig": (
        "Constructed variable; inspect constructed-variable coverage",
        all_rows
    ),

    "fin26a": (
        "Respondents with an account: account = 1",
        lambda: equals_one("account")
    ),

    "fin26b": (
        "Respondents with an account: account = 1",
        lambda: equals_one("account")
    ),

    "fin28": (
        "Respondents who made a domestic remittance: fh1 = 1",
        lambda: equals_one("fh1")
    ),

    "fin29": (
        "Respondents who received a domestic remittance: fh2 = 1",
        lambda: equals_one("fh2")
    ),

    "con18": (
        "Respondents with a mobile phone: con1 = 1",
        lambda: equals_one("con1")
    ),

    "con19": (
        "Respondents with a phone lock: con18 = 1",
        lambda: equals_one("con18")
    ),

    "con21": (
        "Respondents with a mobile phone: con1 = 1",
        lambda: equals_one("con1")
    ),

    "con22": (
        "Respondents who received a scam call/message: con21 = 1",
        lambda: equals_one("con21")
    ),

    "con23": (
        "Respondents with a mobile phone: con1 = 1",
        lambda: equals_one("con1")
    ),

    "saved": (
        "Constructed variable; all respondent records expected",
        all_rows
    ),

    "fin24a": (
        "Respondents who reported a possible main source of emergency funds: "
        "fin24 in 1..6",
        lambda: in_values("fin24", [1, 2, 3, 4, 5, 6])
    ),

    "fin24b": (
        "No conditional routing note applied in this audit; "
        "assess coverage across all records",
        all_rows
    ),

    "fin19": (
        "No conditional routing note applied in this audit; "
        "assess coverage across all records",
        all_rows
    ),
}


# ---------------------------------------------------------------------
# 6. DK AND REFUSED CODES
# ---------------------------------------------------------------------

# These are variable-specific codes from the current codebook review.
# Unexpected codes are reported separately; they are not silently recoded.

special = {
    "con1": {"dk": [3], "refused": [4]},
    "internet_use": {"dk": [], "refused": []},
    "con9": {"dk": [8], "refused": [9]},
    "con12": {"dk": [8], "refused": [9]},
    "account_fin": {"dk": [], "refused": []},
    "account_mob": {"dk": [], "refused": []},
    "anydigpayment": {"dk": [], "refused": []},
    "merchantpay_dig": {"dk": [], "refused": []},
    "fin26a": {"dk": [3], "refused": [4]},
    "fin26b": {"dk": [3], "refused": [4]},
    "fin28": {"dk": [3], "refused": [4]},
    "fin29": {"dk": [3], "refused": [4]},
    "con18": {"dk": [8], "refused": [9]},
    "con19": {"dk": [8], "refused": [9]},
    "con21": {"dk": [8], "refused": [9]},
    "con22": {"dk": [8], "refused": [9]},
    "con23": {"dk": [8], "refused": [9]},
    "saved": {"dk": [], "refused": []},
    "fin24a": {"dk": [4], "refused": [5]},
    "fin24b": {"dk": [5], "refused": [6]},
    "fin19": {"dk": [3], "refused": [4]},
}


# ---------------------------------------------------------------------
# 7. EXPECTED VALID RESPONSE CODES
# ---------------------------------------------------------------------

expected_valid = {
    "con1": [1, 2],
    "internet_use": [0, 1],
    "con9": [1, 2],
    "con12": [1, 2, 3, 4, 7],
    "account_fin": [0, 1],
    "account_mob": [0, 1],
    "anydigpayment": [0, 1],
    "merchantpay_dig": [0, 1],
    "fin26a": [1, 2],
    "fin26b": [1, 2],
    "fin28": [1, 2],
    "fin29": [1, 2],
    "con18": [1, 2],
    "con19": [1, 2],
    "con21": [1, 2],
    "con22": [1, 2],
    "con23": [1, 2],
    "saved": [0, 1],
    "fin24a": [1, 2, 3],
    "fin24b": [1, 2, 3, 4],
    "fin19": [1, 2],
}


# ---------------------------------------------------------------------
# 8. PARENT COLUMN REQUIREMENTS
# ---------------------------------------------------------------------

required_parents = {
    "con9": ["con1"],
    "con12": ["con1"],
    "con18": ["con1"],
    "con21": ["con1"],
    "con23": ["con1"],
    "con19": ["con18"],
    "con22": ["con21"],
    "fin26a": ["account"],
    "fin26b": ["account"],
    "fin28": ["fh1"],
    "fin29": ["fh2"],
    "fin24a": ["fin24"],
}


# ---------------------------------------------------------------------
# 9. AUDIT EACH VARIABLE
# ---------------------------------------------------------------------

eligibility_rows = []
code_rows = []
routing_rows = []

for variable, (eligibility_label, eligibility_function) in eligibility.items():

    print(f"Auditing {variable}...")

    # Check candidate column.
    if variable not in df.columns:
        eligibility_rows.append({
            "variable": variable,
            "eligibility_rule": eligibility_label,
            "status": "FEATURE_COLUMN_MISSING",
        })
        continue

    # Check parent columns.
    parent_columns = required_parents.get(variable, [])

    missing_parents = [
        parent for parent in parent_columns
        if parent not in df.columns
    ]

    if missing_parents:
        eligibility_rows.append({
            "variable": variable,
            "eligibility_rule": eligibility_label,
            "status": "PARENT_COLUMN_MISSING",
            "missing_parent_columns": ", ".join(missing_parents),
        })
        continue

    # FIX: all eligibility functions now accept a no-argument call.
    eligible = eligibility_function()

    # Convert candidate variable to numeric for code comparisons.
    values = pd.to_numeric(
        df[variable], errors="coerce"
    )

    code_definition = special.get(
        variable,
        {"dk": [], "refused": []}
    )

    dk_codes = code_definition["dk"]
    refused_codes = code_definition["refused"]

    dk_mask = values.isin(dk_codes)
    refused_mask = values.isin(refused_codes)

    missing_mask = values.isna()

    observed_mask = (
        values.notna()
        & ~dk_mask
        & ~refused_mask
    )

    valid_codes = expected_valid.get(variable, [])

    valid_domain_mask = values.isin(valid_codes)

    unexpected_mask = (
        values.notna()
        & ~dk_mask
        & ~refused_mask
        & ~valid_domain_mask
    )

    # Counts within the proposed eligible population.
    eligible_n = int(eligible.sum())

    eligible_observed_n = int(
        (eligible & observed_mask).sum()
    )

    eligible_dk_n = int(
        (eligible & dk_mask).sum()
    )

    eligible_refused_n = int(
        (eligible & refused_mask).sum()
    )

    eligible_missing_n = int(
        (eligible & missing_mask).sum()
    )

    observed_outside_eligible_n = int(
        ((~eligible) & observed_mask).sum()
    )

    eligible_unexpected_n = int(
        (eligible & unexpected_mask).sum()
    )

    if eligible_n > 0:
        eligible_coverage = (
            eligible_observed_n / eligible_n
        ) * 100
    else:
        eligible_coverage = None

    if eligible_coverage is None:
        screening_guidance = "Cannot calculate"
    elif eligible_coverage >= 60:
        screening_guidance = (
            "At least 60% valid coverage among proposed eligible respondents"
        )
    else:
        screening_guidance = (
            "Below 60% among proposed eligible respondents; review, "
            "not automatic exclusion"
        )

    # Eligibility-aware summary.
    eligibility_rows.append({
        "variable": variable,
        "eligibility_rule": eligibility_label,
        "total_rows": len(df),
        "eligible_respondents_n": eligible_n,
        "eligible_respondents_percent_of_dataset": round(
            eligible_n / len(df) * 100, 3
        ),
        "valid_observed_among_eligible_n": eligible_observed_n,
        "valid_coverage_among_eligible_percent": (
            round(eligible_coverage, 3)
            if eligible_coverage is not None
            else None
        ),
        "dk_among_eligible_n": eligible_dk_n,
        "refused_among_eligible_n": eligible_refused_n,
        "blank_among_eligible_n": eligible_missing_n,
        "observed_responses_outside_eligible_universe_n":
            observed_outside_eligible_n,
        "unexpected_codes_inside_eligible_universe_n":
            eligible_unexpected_n,
        "screening_guidance": screening_guidance,
        "status": "REVIEW_ROUTING_AND_CODE_VALIDITY",
    })

    # Response-code frequency table.
    response_counts = values.value_counts(dropna=False)

    for response_code, frequency in response_counts.items():

        if pd.isna(response_code):
            response_label = "<MISSING>"
            inside_valid_domain = False
            is_dk = False
            is_refused = False
        else:
            response_label = response_code
            inside_valid_domain = response_code in valid_codes
            is_dk = response_code in dk_codes
            is_refused = response_code in refused_codes

        code_rows.append({
            "variable": variable,
            "response_code": response_label,
            "frequency": int(frequency),
            "percent_of_all_rows": round(
                frequency / len(df) * 100, 3
            ),
            "inside_expected_valid_domain": inside_valid_domain,
            "is_dk_code": is_dk,
            "is_refused_code": is_refused,
        })

    # Parent-child routing summary.
    routing_rows.append({
        "child_variable": variable,
        "parent_eligibility_rule": eligibility_label,
        "eligible_n": eligible_n,
        "observed_inside_eligible_n": eligible_observed_n,
        "missing_inside_eligible_n": eligible_missing_n,
        "dk_inside_eligible_n": eligible_dk_n,
        "refused_inside_eligible_n": eligible_refused_n,
        "observed_outside_eligible_n": observed_outside_eligible_n,
        "unexpected_codes_inside_eligible_n": eligible_unexpected_n,
        "interpretation": (
            "Observed responses outside the proposed eligible population "
            "require checking the parent definition and exact questionnaire "
            "routing before preprocessing."
        ),
    })


# ---------------------------------------------------------------------
# 10. SAVE OUTPUTS
# ---------------------------------------------------------------------

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

eligibility_df = pd.DataFrame(eligibility_rows)
codes_df = pd.DataFrame(code_rows)
routing_df = pd.DataFrame(routing_rows)

eligibility_df.to_csv(
    OUT_ELIG,
    index=False,
    encoding="utf-8-sig"
)

codes_df.to_csv(
    OUT_CODES,
    index=False,
    encoding="utf-8-sig"
)

routing_df.to_csv(
    OUT_ROUTING,
    index=False,
    encoding="utf-8-sig"
)


# ---------------------------------------------------------------------
# 11. COMPLETION SUMMARY
# ---------------------------------------------------------------------

print("\n" + "=" * 65)
print("STAGE 2K ELIGIBILITY-AWARE AUDIT COMPLETED")
print("=" * 65)

print(f"Raw dataset rows: {len(df):,}")
print(f"Variables configured for audit: {len(eligibility)}")

print("\nGenerated files:")
print(f"1. {OUT_ELIG}")
print(f"2. {OUT_CODES}")
print(f"3. {OUT_ROUTING}")

print("\nImportant:")
print("- No respondent cohort was created.")
print("- No rows were removed.")
print("- No values were imputed.")
print("- No response values were recoded.")
print("- No dimension scores were calculated.")
print("- No clustering was performed.")
print(
    "- Proposed eligibility rules must be verified before "
    "they are used for preprocessing."
)
print("=" * 65)
