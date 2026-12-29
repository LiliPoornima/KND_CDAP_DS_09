
from pathlib import Path
import json
from datetime import datetime, timezone

import pandas as pd


# ============================================================
# STAGE 2O-M: DIMENSION SCORING METHODOLOGY DESIGN
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = (
    PROJECT_ROOT
    / "data"
    / "financial_inclusion"
    / "raw"
    / "findex_microdata_2025_labelled_update112425.csv"
)

PREVIOUS_DICTIONARY = (
    PROJECT_ROOT
    / "outputs"
    / "financial_inclusion"
    / "reports"
    / "16_verified_feature_dictionary"
    / "170_stage2o_l_verified_feature_dictionary.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "financial_inclusion"
    / "reports"
    / "17_dimension_scoring_design"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 1. Proposed feature scoring specifications
# ------------------------------------------------------------

FEATURES = [

    # CONNECTIVITY
    {
        "variable": "con1",
        "dimension": "Connectivity",
        "proposed_method": "Binary",
        "mapping": "1=1.0; 2=0.0",
        "eligibility": "General respondent question",
        "missing_rule": "Codes 3 and 4 are special responses; retain as missing for scoring.",
        "direction": "Higher score indicates phone access.",
        "approval": "PENDING_REVIEW",
        "notes": "Phone access indicator."
    },
    {
        "variable": "internet_use",
        "dimension": "Connectivity",
        "proposed_method": "Binary",
        "mapping": "1=1.0; 0=0.0",
        "eligibility": "General respondent question",
        "missing_rule": "No special codes documented.",
        "direction": "Higher score indicates internet use.",
        "approval": "PENDING_REVIEW",
        "notes": "Codebook variable internet; raw column internet_use, as confirmed by user."
    },
    {
        "variable": "con9",
        "dimension": "Connectivity",
        "proposed_method": "Binary technology category",
        "mapping": "1 smartphone=1.0; 2 basic phone=0.0",
        "eligibility": "Respondents with a mobile phone",
        "missing_rule": "8 and 9 are special responses; not scored.",
        "direction": "Smartphone access receives the higher proposed score.",
        "approval": "PENDING_REVIEW",
        "notes": "This is a technology-access proxy, not a complete measure of connectivity."
    },
    {
        "variable": "con12",
        "dimension": "Connectivity",
        "proposed_method": "Ordinal frequency",
        "mapping": "1=1.00; 2=0.75; 3=0.50; 4=0.25; 7=0.00",
        "eligibility": "Respondents with a mobile phone",
        "missing_rule": "8 and 9 are special responses; not scored.",
        "direction": "More frequent phone use receives a higher score.",
        "approval": "PENDING_REVIEW",
        "notes": "Proposed equal-step ordinal mapping. Review before approval."
    },

    # FINANCIAL ACCESS
    {
        "variable": "account",
        "dimension": "Financial Access",
        "proposed_method": "Binary",
        "mapping": "1=1.0; 0=0.0",
        "eligibility": "General respondent population",
        "missing_rule": "No special codes documented.",
        "direction": "Account access receives the higher score.",
        "approval": "PENDING_REVIEW",
        "notes": "Constructed indicator covering FI and/or mobile money accounts."
    },
    {
        "variable": "account_mob",
        "dimension": "Financial Access",
        "proposed_method": "Binary",
        "mapping": "1=1.0; 0=0.0",
        "eligibility": "Variable-specific question universe",
        "missing_rule": "Missing values must not automatically be treated as no.",
        "direction": "Mobile money access/use receives the higher score.",
        "approval": "PENDING_REVIEW",
        "notes": "Review relationship with the constructed account indicator."
    },
    {
        "variable": "fin2",
        "dimension": "Financial Access",
        "proposed_method": "Binary",
        "mapping": "1=1.0; 2=0.0",
        "eligibility": "General respondent question",
        "missing_rule": "3 and 4 are special responses; not scored.",
        "direction": "ATM/debit card ownership receives the higher score.",
        "approval": "PENDING_REVIEW",
        "notes": "Card access indicator."
    },

    # DIGITAL FINANCIAL USAGE
    {
        "variable": "anydigpayment",
        "dimension": "Digital Financial Usage",
        "proposed_method": "Binary",
        "mapping": "1=1.0; 0=0.0",
        "eligibility": "Constructed indicator question universe",
        "missing_rule": "Missing values are not automatically zero.",
        "direction": "Digital payment activity receives the higher score.",
        "approval": "PENDING_REVIEW",
        "notes": "Broad digital payment indicator."
    },
    {
        "variable": "pay_utilities",
        "dimension": "Digital Financial Usage",
        "proposed_method": "Categorical derived indicator",
        "mapping": "1 account=1.0; 2 cash=0.0; 3 other=N/A; 4 no payment=N/A",
        "eligibility": "Utility-payment question universe",
        "missing_rule": "5 is special; no payment is not automatically treated as digital non-use.",
        "direction": "Account-based utility payment receives the higher score.",
        "approval": "PENDING_REVIEW",
        "notes": "Other payment method requires further semantic review."
    },
    {
        "variable": "receive_wages",
        "dimension": "Digital Financial Usage",
        "proposed_method": "Categorical derived indicator",
        "mapping": "1 account=1.0; 2 cash=0.0; 3 other=N/A; 4 no wage payment=N/A",
        "eligibility": "Wage-payment question universe",
        "missing_rule": "5 is special; no wage payment is not automatically treated as non-use.",
        "direction": "Account-based wage receipt receives the higher score.",
        "approval": "PENDING_REVIEW",
        "notes": "Other payment method requires further semantic review."
    },
    {
        "variable": "receive_transfers",
        "dimension": "Digital Financial Usage",
        "proposed_method": "Categorical derived indicator",
        "mapping": "1 account=1.0; 2 cash=0.0; 3 other=N/A; 4 no transfer=N/A",
        "eligibility": "Government-transfer question universe",
        "missing_rule": "5 is special; no transfer is not automatically treated as non-use.",
        "direction": "Account-based transfer receipt receives the higher score.",
        "approval": "PENDING_REVIEW",
        "notes": "Other payment method requires further semantic review."
    },
    {
        "variable": "domestic_remittances",
        "dimension": "Digital Financial Usage",
        "proposed_method": "Categorical derived indicator",
        "mapping": "1 account=1.0; 2 other method=N/A; 3 no remittance=N/A",
        "eligibility": "Domestic-remittance question universe",
        "missing_rule": "4 is special; no remittance is not automatically treated as non-use.",
        "direction": "Account-based remittance receives the higher score.",
        "approval": "PENDING_REVIEW",
        "notes": "Do not infer digital use from the other-method category."
    },

    # DIGITAL SAFETY
    {
        "variable": "con18",
        "dimension": "Digital Safety",
        "proposed_method": "Binary protective behaviour",
        "mapping": "1=1.0; 2=0.0",
        "eligibility": "Respondents with a mobile phone",
        "missing_rule": "8 and 9 are special; not scored.",
        "direction": "Having a phone lock receives the higher score.",
        "approval": "PENDING_REVIEW",
        "notes": "Protective behaviour indicator."
    },
    {
        "variable": "con19",
        "dimension": "Digital Safety",
        "proposed_method": "Conditional binary protective behaviour",
        "mapping": "1=1.0; 2=0.0",
        "eligibility": "Only respondents with a phone lock (con18=1)",
        "missing_rule": "Not eligible respondents must remain not applicable. 8 and 9 are special.",
        "direction": "Ability to change security credentials receives the higher score.",
        "approval": "PENDING_REVIEW",
        "notes": "Do not assign zero to respondents without a phone lock."
    },
    {
        "variable": "con21",
        "dimension": "Digital Safety",
        "proposed_method": "Reverse binary risk exposure",
        "mapping": "1 scam exposure=0.0; 2 no scam exposure=1.0",
        "eligibility": "Respondents with a mobile phone",
        "missing_rule": "8 and 9 are special; not scored.",
        "direction": "Lower scam exposure receives the higher safety score.",
        "approval": "PENDING_REVIEW",
        "notes": "Risk exposure indicator."
    },
    {
        "variable": "con23",
        "dimension": "Digital Safety",
        "proposed_method": "Reverse binary risk exposure",
        "mapping": "1 unwanted content exposure=0.0; 2 no exposure=1.0",
        "eligibility": "Respondents with a mobile phone",
        "missing_rule": "8 and 9 are special; not scored.",
        "direction": "Lower unwanted-content exposure receives the higher safety score.",
        "approval": "PENDING_REVIEW",
        "notes": "Risk exposure indicator."
    },

    # FINANCIAL RESILIENCE
    {
        "variable": "saved",
        "dimension": "Financial Resilience",
        "proposed_method": "Binary",
        "mapping": "1=1.0; 0=0.0",
        "eligibility": "Constructed indicator question universe",
        "missing_rule": "Missing values are not automatically zero.",
        "direction": "Saving activity receives the higher score.",
        "approval": "PENDING_REVIEW",
        "notes": "Saving activity indicator."
    },
    {
        "variable": "fin24a",
        "dimension": "Financial Resilience",
        "proposed_method": "Reverse ordinal",
        "mapping": "1 very difficult=0.0; 2 somewhat difficult=0.5; 3 no difficulty=1.0",
        "eligibility": "Respondents reporting a possible main source of emergency funds",
        "missing_rule": "4 and 5 are special. Ineligible respondents remain not applicable.",
        "direction": "Less difficulty obtaining emergency funds receives the higher score.",
        "approval": "PENDING_REVIEW",
        "notes": "Conditional indicator; do not assign a score to ineligible respondents."
    },
    {
        "variable": "fin24b",
        "dimension": "Financial Resilience",
        "proposed_method": "Ordinal",
        "mapping": "1=0.00; 2=0.33; 3=0.67; 4=1.00",
        "eligibility": "General respondent question",
        "missing_rule": "5 and 6 are special; not scored.",
        "direction": "Longer household expense coverage receives the higher score.",
        "approval": "PENDING_REVIEW",
        "notes": "Proposed equal-step ordinal mapping."
    }
]


# ------------------------------------------------------------
# 2. Dimension-level aggregation proposal
# ------------------------------------------------------------

DIMENSIONS = [
    {
        "dimension": "Connectivity",
        "features": 4,
        "minimum_observed_features": 2,
        "aggregation": "Mean of eligible, valid feature scores",
        "approval": "PENDING_REVIEW",
        "notes": "Conditional phone questions must not penalise non-phone owners."
    },
    {
        "dimension": "Financial Access",
        "features": 3,
        "minimum_observed_features": 2,
        "aggregation": "Mean of eligible, valid feature scores",
        "approval": "PENDING_REVIEW",
        "notes": "Review overlap between account and account_mob."
    },
    {
        "dimension": "Digital Financial Usage",
        "features": 5,
        "minimum_observed_features": 3,
        "aggregation": "Mean of eligible, valid feature scores",
        "approval": "PENDING_REVIEW",
        "notes": "Categorical activity and non-activity responses require careful handling."
    },
    {
        "dimension": "Digital Safety",
        "features": 4,
        "minimum_observed_features": 2,
        "aggregation": "Mean of eligible, valid feature scores",
        "approval": "PENDING_REVIEW",
        "notes": "Protective behaviours and risk exposure are oriented in the same direction."
    },
    {
        "dimension": "Financial Resilience",
        "features": 3,
        "minimum_observed_features": 2,
        "aggregation": "Mean of eligible, valid feature scores",
        "approval": "PENDING_REVIEW",
        "notes": "fin24a has a conditional question universe."
    }
]


# ------------------------------------------------------------
# 3. Validate previous dictionary and raw dataset
# ------------------------------------------------------------

if not RAW_FILE.exists():
    raise FileNotFoundError(f"Raw dataset not found: {RAW_FILE}")

if not PREVIOUS_DICTIONARY.exists():
    raise FileNotFoundError(
        f"Stage 2O-L dictionary not found: {PREVIOUS_DICTIONARY}"
    )

raw = pd.read_csv(RAW_FILE, low_memory=False)
previous = pd.read_csv(PREVIOUS_DICTIONARY)

feature_df = pd.DataFrame(FEATURES)
dimension_df = pd.DataFrame(DIMENSIONS)

expected_variables = set(feature_df["variable"])
raw_variables = set(raw.columns)

missing_variables = sorted(expected_variables - raw_variables)

if missing_variables:
    raise ValueError(
        f"Selected features missing from raw dataset: {missing_variables}"
    )

if len(feature_df) != 19:
    raise ValueError("Expected exactly 19 feature specifications.")

if feature_df["variable"].duplicated().any():
    raise ValueError("Duplicate variables found in scoring design.")

# Confirm the previous dictionary contains all 19 variables.
previous_variables = set(previous["variable"])

if expected_variables != previous_variables:
    raise ValueError(
        "Stage 2O-M feature list does not match Stage 2O-L dictionary."
    )

# Update internet mapping based on the user's explicit confirmation.
feature_df.loc[
    feature_df["variable"] == "internet_use",
    "mapping_status"
] = "CODEBOOK_MATCHED"

# Add design status.
feature_df["scoring_status"] = "PROPOSED_NOT_APPROVED"

# No actual scores are calculated in this stage.


# ------------------------------------------------------------
# 4. Create special-code handling register
# ------------------------------------------------------------

special_rules = [
    {
        "variable": "con1",
        "codes": "3, 4",
        "treatment": "Not scored",
        "reason": "Don't know / refused"
    },
    {
        "variable": "con9",
        "codes": "8, 9",
        "treatment": "Not scored",
        "reason": "Don't know / refused"
    },
    {
        "variable": "con12",
        "codes": "8, 9",
        "treatment": "Not scored",
        "reason": "Don't know / refused"
    },
    {
        "variable": "fin2",
        "codes": "3, 4",
        "treatment": "Not scored",
        "reason": "Don't know / refused"
    },
    {
        "variable": "pay_utilities",
        "codes": "5",
        "treatment": "Not scored",
        "reason": "Don't know / refused"
    },
    {
        "variable": "receive_wages",
        "codes": "5",
        "treatment": "Not scored",
        "reason": "Don't know / refused"
    },
    {
        "variable": "receive_transfers",
        "codes": "5",
        "treatment": "Not scored",
        "reason": "Don't know / refused"
    },
    {
        "variable": "domestic_remittances",
        "codes": "4",
        "treatment": "Not scored",
        "reason": "Don't know / refused"
    },
    {
        "variable": "con18",
        "codes": "8, 9",
        "treatment": "Not scored",
        "reason": "Don't know / refused"
    },
    {
        "variable": "con19",
        "codes": "8, 9",
        "treatment": "Not scored",
        "reason": "Don't know / refused"
    },
    {
        "variable": "con21",
        "codes": "8, 9",
        "treatment": "Not scored",
        "reason": "Don't know / refused"
    },
    {
        "variable": "con23",
        "codes": "8, 9",
        "treatment": "Not scored",
        "reason": "Don't know / refused"
    },
    {
        "variable": "fin24a",
        "codes": "4, 5",
        "treatment": "Not scored",
        "reason": "Don't know / refused"
    },
    {
        "variable": "fin24b",
        "codes": "5, 6",
        "treatment": "Not scored",
        "reason": "Don't know / refused"
    }
]

special_df = pd.DataFrame(special_rules)


# ------------------------------------------------------------
# 5. Save outputs
# ------------------------------------------------------------

feature_output = OUTPUT_DIR / "180_stage2m_feature_scoring_design.csv"
dimension_output = OUTPUT_DIR / "181_stage2m_dimension_aggregation_design.csv"
special_output = OUTPUT_DIR / "182_stage2m_special_code_handling.csv"
summary_output = OUTPUT_DIR / "183_stage2m_run_summary.json"
report_output = OUTPUT_DIR / "184_stage2m_run_report.md"

feature_df.to_csv(feature_output, index=False)
dimension_df.to_csv(dimension_output, index=False)
special_df.to_csv(special_output, index=False)

summary = {
    "stage": "2O-M",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "input_file": str(RAW_FILE),
    "respondent_count": int(len(raw)),
    "economy_count": (
        int(raw["economy"].nunique())
        if "economy" in raw.columns
        else None
    ),
    "feature_count": int(len(feature_df)),
    "dimension_count": int(len(dimension_df)),
    "missing_feature_columns": missing_variables,
    "internet_use_mapping": "CODEBOOK_MATCHED_BY_USER_CONFIRMATION",
    "actual_scores_calculated": False,
    "raw_dataset_modified": False,
    "recoding_performed": False,
    "imputation_performed": False,
    "scaling_performed": False,
    "respondents_removed": False,
    "model_training_performed": False,
    "baseline_5D_k5_modified": False,
    "scoring_methodology_approved": False,
    "approval_status": "PENDING_REVIEW"
}

with open(summary_output, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

report = f"""# Stage 2O-M — Dimension Scoring Methodology Design

## Scope

- Respondents: {len(raw):,}
- Candidate features: {len(feature_df)}
- Dimensions: {len(dimension_df)}
- Missing selected columns: {len(missing_variables)}
- Internet variable mapping: confirmed by user

## Proposed scoring design

The proposed scoring direction is 0 to 1, where higher values
represent stronger inclusion, usage, protection, or resilience.

Feature-level transformations are proposals only.
No scores have been calculated.

## Dimension aggregation

Each dimension has a proposed minimum number of eligible,
valid feature scores. The proposed aggregation is the mean
of the eligible and valid feature scores.

These thresholds remain pending review.

## Important methodological safeguards

- Structural missingness is not automatically zero.
- Don't know and refused codes are not scored.
- Ineligible respondents are not assigned negative responses.
- Conditional questions retain their eligibility rules.
- Categorical variables are not treated as ordinal without justification.
- Digital safety risk indicators are reverse-oriented.
- No respondent records were removed.
- No imputation or scaling was performed.
- No model was trained.
- The raw dataset was not modified.
- The original 5D_k5 baseline was not modified.

## Approval status

All feature transformations and dimension aggregation rules
remain PROPOSED_NOT_APPROVED.

The next step is a methodological review before any score
calculation or preprocessing.
"""

with open(report_output, "w", encoding="utf-8") as f:
    f.write(report)

print("\nSTAGE 2O-M COMPLETED")
print("=" * 55)
print(f"Respondents: {len(raw):,}")
print(f"Features: {len(feature_df)}")
print(f"Dimensions: {len(dimension_df)}")
print(f"Missing columns: {len(missing_variables)}")
print("\nOutputs:")
for path in [
    feature_output,
    dimension_output,
    special_output,
    summary_output,
    report_output
]:
    print(f"- {path}")

print("\nNo scores calculated.")
print("No raw data modified.")
print("Scoring methodology remains pending review.")
