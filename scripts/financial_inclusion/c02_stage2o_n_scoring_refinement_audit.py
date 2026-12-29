
from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd


# ============================================================
# STAGE 2O-N
# Scoring Refinement and Eligibility Review
#
# IMPORTANT:
# - No recoding
# - No imputation
# - No scaling
# - No score calculation
# - No respondent removal
# - No model training
# - No modification of 5D_k5
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = (
    ROOT / "data" / "financial_inclusion" / "raw"
    / "findex_microdata_2025_labelled_update112425.csv"
)

STAGE_M_DIR = (
    ROOT / "outputs" / "financial_inclusion" / "reports"
    / "17_dimension_scoring_design"
)

FEATURE_FILE = (
    STAGE_M_DIR / "180_stage2m_feature_scoring_design.csv"
)

DIMENSION_FILE = (
    STAGE_M_DIR / "181_stage2m_dimension_aggregation_design.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "financial_inclusion" / "reports"
    / "18_scoring_refinement_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 1. Load and validate source data
# ------------------------------------------------------------

if not RAW_FILE.exists():
    raise FileNotFoundError(RAW_FILE)

if not FEATURE_FILE.exists():
    raise FileNotFoundError(FEATURE_FILE)

if not DIMENSION_FILE.exists():
    raise FileNotFoundError(DIMENSION_FILE)

df = pd.read_csv(RAW_FILE, low_memory=False)

feature_design = pd.read_csv(FEATURE_FILE)
dimension_design = pd.read_csv(DIMENSION_FILE)

features = feature_design["variable"].tolist()

if len(features) != 19:
    raise ValueError("Expected exactly 19 selected features.")

missing = [v for v in features if v not in df.columns]

if missing:
    raise ValueError(f"Missing selected columns: {missing}")

if "wpid_random" in df.columns:
    duplicate_ids = int(df["wpid_random"].duplicated().sum())
else:
    duplicate_ids = None

economy_column = "economy" if "economy" in df.columns else None

economy_count = (
    int(df[economy_column].nunique())
    if economy_column else None
)


# ------------------------------------------------------------
# 2. Feature response-category audit
# ------------------------------------------------------------

frequency_rows = []
feature_rows = []

for variable in features:

    series = df[variable]
    counts = series.value_counts(dropna=False)

    nonmissing = int(series.notna().sum())
    missing_count = int(series.isna().sum())

    for code, count in counts.items():

        if pd.isna(code):
            code_label = "MISSING"
        else:
            code_label = str(code)

        frequency_rows.append({
            "variable": variable,
            "response_code": code_label,
            "frequency": int(count),
            "percent_of_all_respondents": round(
                count / len(df) * 100, 4
            ),
            "percent_of_nonmissing": (
                round(count / nonmissing * 100, 4)
                if nonmissing > 0 and not pd.isna(code)
                else None
            )
        })

    feature_rows.append({
        "variable": variable,
        "dimension": feature_design.loc[
            feature_design["variable"] == variable,
            "dimension"
        ].iloc[0],
        "total_respondents": len(df),
        "observed_responses": nonmissing,
        "missing_responses": missing_count,
        "observed_percent": round(
            nonmissing / len(df) * 100, 4
        ),
        "distinct_observed_codes": int(
            series.nunique(dropna=True)
        ),
        "scoring_status": "NOT_CALCULATED"
    })

frequency_df = pd.DataFrame(frequency_rows)
feature_coverage_df = pd.DataFrame(feature_rows)


# ------------------------------------------------------------
# 3. Pairwise overlap and association diagnostics
# ------------------------------------------------------------

pairs = [
    ("account", "account_mob"),
    ("account", "fin2"),
    ("account_mob", "fin2"),
    ("account", "anydigpayment"),
    ("account_mob", "anydigpayment"),
    ("anydigpayment", "pay_utilities"),
    ("anydigpayment", "receive_wages"),
    ("anydigpayment", "receive_transfers"),
    ("anydigpayment", "domestic_remittances"),
    ("con1", "con9"),
    ("con1", "con12"),
    ("con18", "con19"),
    ("con21", "con23"),
    ("saved", "fin24a"),
    ("saved", "fin24b"),
    ("fin24a", "fin24b"),
]

pair_rows = []

for left, right in pairs:

    pair = df[[left, right]].dropna()

    n = len(pair)

    result = {
        "variable_1": left,
        "variable_2": right,
        "both_observed_n": n,
        "both_observed_percent": round(
            n / len(df) * 100, 4
        ),
        "exact_agreement_n": None,
        "exact_agreement_percent": None,
        "cramers_v": None,
        "interpretation": (
            "Descriptive association only; not proof of redundancy."
        )
    }

    if n > 0:

        result["exact_agreement_n"] = int(
            (pair[left] == pair[right]).sum()
        )

        result["exact_agreement_percent"] = round(
            (pair[left] == pair[right]).mean() * 100, 4
        )

        table = pd.crosstab(pair[left], pair[right])

        if table.shape[0] > 1 and table.shape[1] > 1:

            from scipy.stats import chi2_contingency

            chi2 = chi2_contingency(
                table, correction=False
            )[0]

            total = table.to_numpy().sum()

            denominator = total * min(
                table.shape[0] - 1,
                table.shape[1] - 1
            )

            if denominator > 0:

                result["cramers_v"] = round(
                    (chi2 / denominator) ** 0.5, 6
                )

    pair_rows.append(result)

pair_df = pd.DataFrame(pair_rows)


# ------------------------------------------------------------
# 4. Conditional eligibility diagnostics
# ------------------------------------------------------------

conditional_rows = []


def add_conditional_check(
    child,
    parent,
    eligible_condition,
    description
):
    eligible = eligible_condition(df)

    child_observed = df[child].notna()

    eligible_n = int(eligible.sum())

    observed_eligible = int(
        (eligible & child_observed).sum()
    )

    observed_ineligible = int(
        ((~eligible) & child_observed).sum()
    )

    conditional_rows.append({
        "child_variable": child,
        "parent_variable": parent,
        "routing_description": description,
        "eligible_respondents": eligible_n,
        "observed_child_among_eligible": observed_eligible,
        "coverage_among_eligible_percent": (
            round(
                observed_eligible / eligible_n * 100, 4
            )
            if eligible_n else None
        ),
        "observed_child_outside_eligibility": observed_ineligible,
        "interpretation": (
            "Review exceptions against module/economy fielding "
            "and the official questionnaire mapping."
        )
    })


add_conditional_check(
    "con19",
    "con18",
    lambda x: x["con18"] == 1,
    "Respondents with phone lock"
)

add_conditional_check(
    "con22",
    "con21",
    lambda x: x["con21"] == 1,
    "Respondents reporting scam contact"
) if "con22" in df.columns else None


# con9 and con12 are phone-owner questions.
add_conditional_check(
    "con9",
    "con1",
    lambda x: x["con1"] == 1,
    "Respondents reporting phone ownership"
)

add_conditional_check(
    "con12",
    "con1",
    lambda x: x["con1"] == 1,
    "Respondents reporting phone ownership"
)

# fin24a: check observed response coverage, but do not
# infer eligibility from fin24b or invent a parent condition.
conditional_rows.append({
    "child_variable": "fin24a",
    "parent_variable": "fin24",
    "routing_description": (
        "Possible main source of emergency funds; "
        "exact eligibility must follow the codebook."
    ),
    "eligible_respondents": None,
    "observed_child_among_eligible": None,
    "coverage_among_eligible_percent": None,
    "observed_child_outside_eligibility": None,
    "interpretation": (
        "Do not use fin24 as a substitute eligibility rule "
        "without confirming the exact response universe."
    )
})

conditional_df = pd.DataFrame(conditional_rows)


# ------------------------------------------------------------
# 5. Revised feature decision register
# ------------------------------------------------------------

recommendations = {

    "con1": (
        "RETAIN",
        "Primary phone-access indicator."
    ),
    "internet_use": (
        "RETAIN",
        "Primary internet-use indicator; codebook mapping confirmed."
    ),
    "con9": (
        "RETAIN_CONDITIONAL",
        "Smartphone/basic-phone distinction; phone-owner universe."
    ),
    "con12": (
        "RETAIN_CONDITIONAL",
        "Ordinal frequency; test alternative scoring assumptions."
    ),

    "account": (
        "RETAIN_PRIMARY",
        "Broad account-access indicator."
    ),
    "account_mob": (
        "RETAIN_SUPPORTING",
        "Overlaps with account; review separate weighting."
    ),
    "fin2": (
        "RETAIN_SUPPORTING",
        "Card access is distinct from account ownership but related."
    ),

    "anydigpayment": (
        "RETAIN_PRIMARY",
        "Broad digital payment indicator."
    ),
    "pay_utilities": (
        "RETAIN_CATEGORICAL",
        "Preserve account, cash, other and no-payment categories."
    ),
    "receive_wages": (
        "RETAIN_CATEGORICAL",
        "Preserve account, cash, other and no-wage categories."
    ),
    "receive_transfers": (
        "RETAIN_CATEGORICAL",
        "Preserve account, cash, other and no-transfer categories."
    ),
    "domestic_remittances": (
        "RETAIN_CATEGORICAL",
        "Do not infer digital use from other-method responses."
    ),

    "con18": (
        "RETAIN_PROTECTIVE",
        "Phone-lock protection indicator."
    ),
    "con19": (
        "RETAIN_CONDITIONAL",
        "Only eligible for respondents with a phone lock."
    ),
    "con21": (
        "RETAIN_RISK",
        "Scam exposure; reverse direction for safety."
    ),
    "con23": (
        "RETAIN_RISK",
        "Unwanted-content exposure; reverse direction for safety."
    ),

    "saved": (
        "RETAIN_PRIMARY",
        "Saving activity indicator."
    ),
    "fin24a": (
        "RETAIN_CONDITIONAL",
        "Emergency-fund difficulty; exact eligible universe required."
    ),
    "fin24b": (
        "RETAIN_ORDINAL",
        "Emergency expense coverage duration."
    )
}

decision_rows = []

for _, row in feature_design.iterrows():

    variable = row["variable"]
    decision, reason = recommendations[variable]

    decision_rows.append({
        "variable": variable,
        "dimension": row["dimension"],
        "stage2m_proposed_method": row["proposed_method"],
        "stage2m_proposed_mapping": row["mapping"],
        "stage2n_recommendation": decision,
        "methodological_reason": reason,
        "final_scoring_mapping": "NOT_APPROVED",
        "feature_approval": "PENDING_REVIEW"
    })

decision_df = pd.DataFrame(decision_rows)


# ------------------------------------------------------------
# 6. Dimension-level calculation requirements
# ------------------------------------------------------------

dimension_requirements = [
    {
        "dimension": "Connectivity",
        "features": "con1, internet_use, con9, con12",
        "main_issue": "Phone-owner conditional features",
        "requirement": (
            "Separate general connectivity from phone-owner "
            "technology and frequency indicators."
        ),
        "score_calculation_status": "BLOCKED_PENDING_APPROVAL"
    },
    {
        "dimension": "Financial Access",
        "features": "account, account_mob, fin2",
        "main_issue": "Overlapping account and card indicators",
        "requirement": (
            "Review indicator overlap and decide whether "
            "composite or grouped weighting is justified."
        ),
        "score_calculation_status": "BLOCKED_PENDING_APPROVAL"
    },
    {
        "dimension": "Digital Financial Usage",
        "features": (
            "anydigpayment, pay_utilities, receive_wages, "
            "receive_transfers, domestic_remittances"
        ),
        "main_issue": "Categorical activity and payment methods",
        "requirement": (
            "Define activity-specific denominators and distinguish "
            "cash, account, other method and no activity."
        ),
        "score_calculation_status": "BLOCKED_PENDING_APPROVAL"
    },
    {
        "dimension": "Digital Safety",
        "features": "con18, con19, con21, con23",
        "main_issue": "Conditional protection and risk exposure",
        "requirement": (
            "Preserve con19 eligibility and align protective "
            "and risk indicators in the same direction."
        ),
        "score_calculation_status": "BLOCKED_PENDING_APPROVAL"
    },
    {
        "dimension": "Financial Resilience",
        "features": "saved, fin24a, fin24b",
        "main_issue": "Different question universes and constructs",
        "requirement": (
            "Confirm fin24a eligibility and avoid assuming "
            "that emergency-fund difficulty and expense coverage "
            "are interchangeable."
        ),
        "score_calculation_status": "BLOCKED_PENDING_APPROVAL"
    }
]

dimension_requirements_df = pd.DataFrame(
    dimension_requirements
)


# ------------------------------------------------------------
# 7. Summary and report
# ------------------------------------------------------------

frequency_path = OUTPUT_DIR / "185_stage2n_response_category_audit.csv"
coverage_path = OUTPUT_DIR / "186_stage2n_feature_coverage_audit.csv"
pair_path = OUTPUT_DIR / "187_stage2n_feature_overlap_audit.csv"
conditional_path = OUTPUT_DIR / "188_stage2n_conditional_eligibility_audit.csv"
decision_path = OUTPUT_DIR / "189_stage2n_revised_feature_decisions.csv"
dimension_path = OUTPUT_DIR / "190_stage2n_dimension_requirements.csv"
summary_path = OUTPUT_DIR / "191_stage2n_run_summary.json"
report_path = OUTPUT_DIR / "192_stage2n_run_report.md"

frequency_df.to_csv(frequency_path, index=False)
feature_coverage_df.to_csv(coverage_path, index=False)
pair_df.to_csv(pair_path, index=False)
conditional_df.to_csv(conditional_path, index=False)
decision_df.to_csv(decision_path, index=False)
dimension_requirements_df.to_csv(dimension_path, index=False)

summary = {
    "stage": "2O-N",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "respondent_count": int(len(df)),
    "economy_count": economy_count,
    "selected_feature_count": len(features),
    "dimension_count": 5,
    "missing_selected_columns": missing,
    "duplicate_respondent_ids": duplicate_ids,
    "feature_frequency_audit_completed": True,
    "pairwise_overlap_checks": len(pair_df),
    "conditional_checks": len(conditional_df),
    "scores_calculated": False,
    "recoding_performed": False,
    "imputation_performed": False,
    "scaling_performed": False,
    "respondents_removed": False,
    "raw_dataset_modified": False,
    "model_training_performed": False,
    "baseline_5D_k5_modified": False,
    "scoring_methodology_approved": False,
    "approval_status": "PENDING_REVIEW"
}

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

report = f"""# Stage 2O-N — Scoring Refinement and Eligibility Review

## Dataset validation

- Respondents: {len(df):,}
- Economies: {economy_count}
- Selected features: {len(features)}
- Missing selected columns: {len(missing)}
- Duplicate respondent IDs: {duplicate_ids}

## Audits performed

- Feature response-category frequency audit
- Feature coverage audit
- Pairwise overlap and association diagnostics
- Conditional eligibility diagnostics
- Revised feature decision register
- Dimension-level calculation requirements

## Methodological safeguards

No scores were calculated.

No raw values were recoded, imputed or scaled.

No respondents were removed.

No model was trained.

The raw dataset and original 5D_k5 baseline were not modified.

## Important interpretation

Pairwise association does not prove redundancy.

Observed missingness does not automatically establish ineligibility.

Conditional eligibility must be based on the documented questionnaire
routing and economy/module fielding.

Categorical responses must not be converted into ordinal scores
without a defensible interpretation.

## Approval

All scoring decisions remain pending review.
Actual dimension-score calculation is blocked until the scoring
methodology and eligibility rules are approved.
"""

with open(report_path, "w", encoding="utf-8") as f:
    f.write(report)

print("\nSTAGE 2O-N COMPLETED")
print("=" * 55)
print(f"Respondents: {len(df):,}")
print(f"Economies: {economy_count}")
print(f"Selected features: {len(features)}")
print(f"Pairwise checks: {len(pair_df)}")
print(f"Conditional checks: {len(conditional_df)}")
print("\nScores calculated: NO")
print("Raw dataset modified: NO")
print("Scoring approval: PENDING REVIEW")

print("\nOUTPUT FILES:")
for path in [
    frequency_path,
    coverage_path,
    pair_path,
    conditional_path,
    decision_path,
    dimension_path,
    summary_path,
    report_path
]:
    print(path)
