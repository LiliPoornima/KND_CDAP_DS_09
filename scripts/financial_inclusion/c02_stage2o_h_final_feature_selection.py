
from pathlib import Path
import json
import pandas as pd

# ============================================================
# COMPONENT 02
# STAGE 2O-H: FINAL FEATURE SELECTION
# Corrected version
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = (
    PROJECT_ROOT / "data/financial_inclusion/raw/"
    / "findex_microdata_2025_labelled_update112425.csv"
)

INPUT_PATH = (
    PROJECT_ROOT / "outputs/financial_inclusion/processed/"
    / "c02_analysis_dataset_stage2g.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs/financial_inclusion/reports/"
    / "13_final_feature_selection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------

if not RAW_PATH.exists():
    raise FileNotFoundError(f"Raw dataset not found: {RAW_PATH}")

if not INPUT_PATH.exists():
    raise FileNotFoundError(f"Stage 2G dataset not found: {INPUT_PATH}")

raw = pd.read_csv(RAW_PATH, low_memory=False)
data = pd.read_csv(INPUT_PATH, low_memory=False)

if len(raw) != len(data):
    raise ValueError("Raw and Stage 2G row counts differ.")

if not raw["wpid_random"].astype(str).reset_index(drop=True).equals(
    data["wpid_random"].astype(str).reset_index(drop=True)
):
    raise ValueError("Respondent IDs/order do not match.")

# ------------------------------------------------------------
# 2. Existing 27 candidates
# ------------------------------------------------------------

features = [
    "con1", "internet_use", "con9", "con12", "con25", "con26",
    "account", "account_fin", "account_mob", "dig_account", "fin2",
    "anydigpayment", "merchantpay_dig", "pay_utilities",
    "receive_wages", "receive_transfers", "fin3",
    "domestic_remittances",
    "con18", "con19", "con21", "con22", "con23",
    "saved", "fin24", "fin24a", "fin24b"
]

dimensions = {
    "con1": "Connectivity",
    "internet_use": "Connectivity",
    "con9": "Connectivity",
    "con12": "Connectivity",
    "con25": "Connectivity",
    "con26": "Connectivity",

    "account": "Financial Access",
    "account_fin": "Financial Access",
    "account_mob": "Financial Access",
    "dig_account": "Financial Access",
    "fin2": "Financial Access",

    "anydigpayment": "Digital Financial Usage",
    "merchantpay_dig": "Digital Financial Usage",
    "pay_utilities": "Digital Financial Usage",
    "receive_wages": "Digital Financial Usage",
    "receive_transfers": "Digital Financial Usage",
    "fin3": "Digital Financial Usage",
    "domestic_remittances": "Digital Financial Usage",

    "con18": "Digital Safety",
    "con19": "Digital Safety",
    "con21": "Digital Safety",
    "con22": "Digital Safety",
    "con23": "Digital Safety",

    "saved": "Financial Resilience",
    "fin24": "Financial Resilience",
    "fin24a": "Financial Resilience",
    "fin24b": "Financial Resilience"
}

if len(features) != 27 or len(set(features)) != 27:
    raise ValueError("Expected exactly 27 unique features.")

missing = [v for v in features if v not in data.columns]
if missing:
    raise ValueError(f"Features missing from Stage 2G: {missing}")

# ------------------------------------------------------------
# 3. Classify feature type
#
# Skip-pattern:
# A question has an explicit respondent-level parent filter.
#
# Core:
# No respondent-level skip rule identified for this indicator.
#
# Coverage/constructed:
# Constructed indicator or possible module/economy coverage
# limitation. This is NOT automatically a skip pattern.
# ------------------------------------------------------------

skip_rules = {
    "con9": ("con1", "con1 = 1 (yes)"),
    "con12": ("con1", "con1 = 1 (yes)"),
    "con18": ("con1", "con1 = 1 (yes)"),
    "con19": ("con18", "con18 = 1 (yes)"),
    "con21": ("con1", "con1 = 1 (yes)"),
    "con22": ("con21", "con21 = 1 (yes)"),
    "con23": ("con1", "con1 = 1 (yes)"),
    "con25": (
        "con24",
        "con24 = 2, 8 or 9 (no, don't know or refused)"
    ),
    "con26": (
        "con24 or con25",
        "con24 = 1 OR con25 = 1"
    ),
    "fin3": (
        "Fin1 or Fin2",
        'Fin1 = yes OR Fin2 = yes (mapping workbook)'
    ),
    "fin24a": (
        "fin24",
        "fin24 in codes 1 through 6"
    )
}

constructed_features = {
    "internet_use",
    "account",
    "account_fin",
    "account_mob",
    "dig_account",
    "anydigpayment",
    "saved"
}

coverage_features = {
    "account_mob",
    "dig_account",
    "merchantpay_dig",
    "pay_utilities",
    "receive_wages",
    "receive_transfers",
    "domestic_remittances"
}

def classify_feature(variable):
    if variable in skip_rules:
        return "SKIP_PATTERN"
    if variable in coverage_features:
        return "COVERAGE_OR_CONSTRUCTED"
    if variable in constructed_features:
        return "CONSTRUCTED_INDICATOR"
    return "CORE_NO_SKIP_RULE_IDENTIFIED"

# ------------------------------------------------------------
# 4. Selection rationale and cautions
# ------------------------------------------------------------

rationale = {
    "con1": "Foundational mobile phone ownership indicator.",
    "internet_use": "Broad internet-use indicator.",
    "con9": "Phone type; adds smartphone/basic-phone detail.",
    "con12": "Mobile phone use frequency.",
    "con25": "Internet use in the past three months; routing exceptions require review.",
    "con26": "Internet use frequency; conditional on Con24 or Con25 yes.",
    "account": "Overall account ownership indicator.",
    "account_fin": "Financial institution account indicator.",
    "account_mob": "Mobile money account indicator.",
    "dig_account": "Digital account indicator; review overlap with account indicators.",
    "fin2": "Personal debit/ATM card ownership.",
    "anydigpayment": "Broad digital-payment indicator.",
    "merchantpay_dig": "Specific digital merchant-payment behaviour.",
    "pay_utilities": "Utility-payment behaviour.",
    "receive_wages": "Digital receipt of wages.",
    "receive_transfers": "Digital receipt of transfers.",
    "fin3": "Use of card or mobile phone to access a financial institution account.",
    "domestic_remittances": "Domestic remittance behaviour.",
    "con18": "Phone lock protection.",
    "con19": "Ability to change phone security credentials.",
    "con21": "Scam call/text exposure.",
    "con22": "Sending money to an unknown person following a scam request.",
    "con23": "Unwanted/offensive message or media exposure.",
    "saved": "Saving behaviour.",
    "fin24": "Main source of emergency money.",
    "fin24a": "Difficulty raising emergency funds.",
    "fin24b": "Household expense coverage following loss of main income."
}

cautions = {
    "con25": "Do not score until routing exceptions are reviewed.",
    "con26": "Use the Con24 OR Con25 yes eligibility rule.",
    "fin3": "Exact Fin1/Fin2 source-column mapping is not yet verified.",
    "account": "Avoid double-counting with account_fin and account_mob.",
    "account_fin": "Overlaps with the overall account indicator.",
    "account_mob": "Overlaps with the overall account indicator.",
    "dig_account": "Review overlap with account indicators.",
    "anydigpayment": "Avoid double-counting with specific payment behaviours.",
    "merchantpay_dig": "Specific behaviour may overlap with anydigpayment.",
    "con21": "Risk-exposure indicator; direction needs careful interpretation.",
    "con22": "Risk-outcome indicator; direction needs careful interpretation.",
    "con23": "Risk-exposure indicator; direction needs careful interpretation.",
    "fin24": "Categorical variable; do not assume a numeric scale.",
    "fin24a": "Check ordinal direction and special codes.",
    "fin24b": "Check ordinal direction and special codes."
}

# ------------------------------------------------------------
# 5. Descriptive feature diagnostics
# ------------------------------------------------------------

records = []

for variable in features:
    s = data[variable]
    n = int(s.notna().sum())
    missing_n = int(s.isna().sum())

    if variable in skip_rules:
        parent, rule = skip_rules[variable]
    else:
        parent, rule = "", "No explicit respondent-level skip rule recorded."

    if variable == "fin3":
        routing_status = "PENDING_SOURCE_COLUMN_MAPPING"
    elif variable == "con25":
        routing_status = "EXCEPTION_REVIEW_REQUIRED"
    elif variable in skip_rules:
        routing_status = "RULE_IDENTIFIED"
    elif variable in coverage_features:
        routing_status = "ECONOMY_COVERAGE_REVIEW"
    else:
        routing_status = "NO_SKIP_RULE_IDENTIFIED"

    records.append({
        "variable": variable,
        "dimension": dimensions[variable],
        "feature_type": classify_feature(variable),
        "parent_variable": parent,
        "eligibility_rule": rule,
        "routing_status": routing_status,
        "decision": "RETAIN_AS_CANDIDATE",
        "selection_rationale": rationale[variable],
        "scoring_caution": cautions.get(
            variable,
            "Confirm coding direction and valid response categories before scoring."
        ),
        "respondents_total": len(data),
        "nonmissing_n": n,
        "missing_n": missing_n,
        "nonmissing_percent": round(n / len(data) * 100, 3),
        "missing_percent": round(missing_n / len(data) * 100, 3),
        "economies_with_observed_values": int(
            data.loc[s.notna(), "economy"].nunique()
        ),
        "approved_for_dimension_scoring": False
    })

register = pd.DataFrame(records)

# ------------------------------------------------------------
# 6. Routing checks
# ------------------------------------------------------------

routing_results = []

def add_check(variable, rule, eligible, observed, status):
    eligible = pd.Series(eligible, index=raw.index).fillna(False).astype(bool)
    observed = pd.Series(observed, index=raw.index).fillna(False).astype(bool)

    routing_results.append({
        "variable": variable,
        "eligibility_rule": rule,
        "eligible_n": int(eligible.sum()),
        "observed_inside_n": int((eligible & observed).sum()),
        "observed_outside_n": int((~eligible & observed).sum()),
        "status": status
    })

# con9, con12, con18, con21 and con23
for variable in ["con9", "con12", "con18", "con21", "con23"]:
    add_check(
        variable,
        "con1 = 1",
        raw["con1"].eq(1),
        raw[variable].notna(),
        "CHECKED"
    )

# con19
add_check(
    "con19",
    "con18 = 1",
    raw["con18"].eq(1),
    raw["con19"].notna(),
    "CHECKED"
)

# con22
add_check(
    "con22",
    "con21 = 1",
    raw["con21"].eq(1),
    raw["con22"].notna(),
    "CHECKED"
)

# con25
con25_eligible = raw["con24"].isin([2, 8, 9])
add_check(
    "con25",
    "con24 in [2, 8, 9]",
    con25_eligible,
    raw["con25"].notna(),
    "EXCEPTION_REVIEW_REQUIRED"
)

con25_outside = raw["con25"].notna() & ~con25_eligible
con25_substantive_outside = (
    raw["con25"].isin([1, 2]) & ~con25_eligible
)

# con26
con26_eligible = raw["con24"].eq(1) | raw["con25"].eq(1)
add_check(
    "con26",
    "con24 = 1 OR con25 = 1",
    con26_eligible,
    raw["con26"].notna(),
    "CHECKED"
)

# fin24a
fin24a_eligible = raw["fin24"].isin([1, 2, 3, 4, 5, 6])
add_check(
    "fin24a",
    "fin24 in [1, 2, 3, 4, 5, 6]",
    fin24a_eligible,
    raw["fin24a"].notna(),
    "CHECKED"
)

# fin3 cannot yet be validated using raw variable names.
# The mapping workbook uses Fin1 OR Fin2, but raw Fin1
# is not present as a column. Do not substitute a proxy.
fin3_source_columns = [
    c for c in ["fin1", "fin2"] if c in raw.columns
]

if "fin1" in raw.columns:
    fin3_eligible = raw["fin1"].eq(1) | raw["fin2"].eq(1)
    add_check(
        "fin3",
        "fin1 = 1 OR fin2 = 1",
        fin3_eligible,
        raw["fin3"].notna(),
        "CHECKED"
    )
else:
    routing_results.append({
        "variable": "fin3",
        "eligibility_rule": "Fin1 = yes OR Fin2 = yes (mapping workbook)",
        "eligible_n": None,
        "observed_inside_n": None,
        "observed_outside_n": None,
        "status": "PENDING_RAW_SOURCE_COLUMN_MAPPING"
    })

routing_audit = pd.DataFrame(routing_results)

# ------------------------------------------------------------
# 7. Redundancy review notes
# ------------------------------------------------------------

redundancy = pd.DataFrame([
    {
        "feature_group": "Account ownership",
        "variables": "account; account_fin; account_mob; dig_account",
        "issue": "Related account ownership constructs.",
        "recommendation": "Compare definitions and avoid counting overlapping indicators equally."
    },
    {
        "feature_group": "Digital payments",
        "variables": "anydigpayment; merchantpay_dig; pay_utilities",
        "issue": "Overall and specific payment behaviours may overlap.",
        "recommendation": "Use an aggregate or carefully designed sub-indicators, not duplicate equal weighting."
    },
    {
        "feature_group": "Financial resilience",
        "variables": "fin24; fin24a; fin24b",
        "issue": "Different response formats and concepts.",
        "recommendation": "Keep separate until coding direction and scoring design are reviewed."
    },
    {
        "feature_group": "Digital safety",
        "variables": "con18; con19; con21; con22; con23",
        "issue": "Protective behaviour and adverse exposure/outcome indicators are mixed.",
        "recommendation": "Do not combine without explicit direction and eligible-population rules."
    }
])

# ------------------------------------------------------------
# 8. Dimension summary
# ------------------------------------------------------------

dimension_summary = (
    register.groupby("dimension")
    .agg(
        candidate_count=("variable", "count"),
        skip_pattern_count=(
            "feature_type",
            lambda x: int((x == "SKIP_PATTERN").sum())
        ),
        constructed_count=(
            "feature_type",
            lambda x: int((x == "CONSTRUCTED_INDICATOR").sum())
        ),
        coverage_or_constructed_count=(
            "feature_type",
            lambda x: int((x == "COVERAGE_OR_CONSTRUCTED").sum())
        ),
        mean_nonmissing_percent=("nonmissing_percent", "mean"),
        mean_missing_percent=("missing_percent", "mean")
    )
    .reset_index()
)

dimension_summary[
    ["mean_nonmissing_percent", "mean_missing_percent"]
] = dimension_summary[
    ["mean_nonmissing_percent", "mean_missing_percent"]
].round(2)

# ------------------------------------------------------------
# 9. Save outputs
# ------------------------------------------------------------

outputs = {
    "130_final_feature_decision_register.csv": register,
    "131_final_selected_feature_register.csv": register,
    "132_final_dimension_feature_summary.csv": dimension_summary,
    "133_final_routing_rules.csv": routing_audit,
    "134_final_redundancy_review.csv": redundancy
}

for filename, frame in outputs.items():
    frame.to_csv(OUTPUT_DIR / filename, index=False)

summary = {
    "stage": "2O-H",
    "candidate_feature_count": len(features),
    "dimension_count": int(register["dimension"].nunique()),
    "skip_pattern_feature_count": int(
        (register["feature_type"] == "SKIP_PATTERN").sum()
    ),
    "constructed_feature_count": int(
        (register["feature_type"] == "CONSTRUCTED_INDICATOR").sum()
    ),
    "coverage_or_constructed_feature_count": int(
        (register["feature_type"] == "COVERAGE_OR_CONSTRUCTED").sum()
    ),
    "respondent_count": int(len(data)),
    "economy_count": int(data["economy"].nunique()),
    "con25_observed_outside_expected_route": int(con25_outside.sum()),
    "con25_substantive_outside_expected_route": int(
        con25_substantive_outside.sum()
    ),
    "fin3_routing_status": (
        "PENDING_RAW_SOURCE_COLUMN_MAPPING"
        if "fin1" not in raw.columns else "CHECKED"
    ),
    "feature_scoring_approved": False,
    "recoding_performed": False,
    "imputation_performed": False,
    "scaling_performed": False,
    "respondents_removed": 0,
    "model_training_performed": False
}

summary_path = OUTPUT_DIR / "135_final_feature_selection_summary.json"
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

report = f"""# Stage 2O-H: Final Feature Selection

## Dataset
- Respondents: {len(data):,}
- Economies: {data['economy'].nunique()}
- Candidate features: {len(features)}

## Feature classification
- Skip-pattern features: {summary['skip_pattern_feature_count']}
- Constructed features: {summary['constructed_feature_count']}
- Coverage/constructed features: {summary['coverage_or_constructed_feature_count']}

## Routing issues
- con25 observed outside expected route: {int(con25_outside.sum())}
- con25 substantive outside expected route: {int(con25_substantive_outside.sum())}
- fin3 routing: {summary['fin3_routing_status']}

The Indicator Mapping workbook specifies Fin1 OR Fin2 = yes for Fin3.
The raw dataset does not contain a column named fin1.
No proxy variable was substituted. Fin3 remains a candidate pending
verification of the exact source-column mapping.

## Feature-selection decision
All 27 variables remain candidates at this stage.
This is not approval to include all variables in dimension scores.
Redundancy, response coding, eligible populations and coverage
must be considered before dimension scoring.

## Processing restrictions
- No recoding.
- No imputation.
- No scaling.
- No respondents removed.
- No model training.
- No dimension scores created.
"""

report_path = OUTPUT_DIR / "134_final_feature_selection_report.md"
report_path.write_text(report, encoding="utf-8")

print("\nSTAGE 2O-H COMPLETED")
print(json.dumps(summary, indent=4))

print("\nDIMENSION SUMMARY")
print(dimension_summary.to_string(index=False))

print("\nROUTING AUDIT")
print(routing_audit.to_string(index=False))

print("\nOUTPUT FILES")
for filename in list(outputs.keys()) + [
    "134_final_feature_selection_report.md",
    "135_final_feature_selection_summary.json"
]:
    print(OUTPUT_DIR / filename)
