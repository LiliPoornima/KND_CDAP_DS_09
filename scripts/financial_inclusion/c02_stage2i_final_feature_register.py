"""
C02 Stage 2I: Final Feature Selection Register
Reads the Stage 2H/2I focused audit outputs and creates a documented
feature-selection register. It does NOT create scores, impute data,
or modify the existing clustering baseline.

Run from the repository root:
python scripts/financial_inclusion/c02_stage2i_final_feature_register.py
"""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = (
    ROOT / "outputs" / "financial_inclusion" / "reports"
    / "05_conditional_feature_expansion"
)
VALIDATION_FILE = REPORT_DIR / "26_focused_feature_validation.csv"
CODES_FILE = REPORT_DIR / "27_focused_feature_response_codes.csv"
OUTPUT_FILE = REPORT_DIR / "28_final_feature_selection_register.csv"

if not VALIDATION_FILE.exists():
    raise FileNotFoundError(f"Missing input: {VALIDATION_FILE}")
if not CODES_FILE.exists():
    raise FileNotFoundError(f"Missing input: {CODES_FILE}")

validation = pd.read_csv(VALIDATION_FILE)
codes = pd.read_csv(CODES_FILE)

# These are codebook-grounded descriptions/routing notes. "Conditional"
# means the feature may be useful, but must not be scored as a general
# respondent-level indicator without preserving its eligible universe.
metadata = {
    "con1": {
        "definition": "Has a mobile phone used to make/receive personal calls",
        "valid_codes": "1=Yes; 2=No",
        "special_codes": "3=Don't know; 4=Refused",
        "eligibility": "General questionnaire item",
        "status": "CORE_CANDIDATE",
        "reason": "Direct measure of mobile phone access; high coverage.",
        "next_check": "Confirm the source variable and retain DK/refused as missing."
    },
    "internet_use": {
        "definition": "Dataset field appears to represent internet use within the past 3 months",
        "valid_codes": "0=No; 1=Yes (observed in dataset)",
        "special_codes": "None observed",
        "eligibility": "Constructed-variable universe; verify mapping to codebook variable 'internet'.",
        "status": "CONDITIONAL",
        "reason": "Conceptually relevant and complete, but dataset name differs from codebook name.",
        "next_check": "Trace preprocessing/source mapping and confirm it is equivalent to codebook 'internet'."
    },
    "con9": {
        "definition": "Type of phone: smartphone or basic text phone",
        "valid_codes": "1=Smartphone; 2=Basic text phone",
        "special_codes": "8=Don't know; 9=Refused",
        "eligibility": "Asked only of respondents who have a mobile phone",
        "status": "CORE_CANDIDATE",
        "reason": "Captures smartphone capability beyond basic phone ownership.",
        "next_check": "Preserve phone-owner eligibility; do not interpret non-asked cases as basic phone."
    },
    "con12": {
        "definition": "Frequency of mobile phone use",
        "valid_codes": "1=Daily; 2=Weekly; 3=Monthly; 4=Less than monthly; 7=Never",
        "special_codes": "8=Don't know; 9=Refused",
        "eligibility": "Asked only of respondents who have a mobile phone",
        "status": "CONDITIONAL",
        "reason": "Measures intensity of use, but overlaps conceptually with phone ownership/use.",
        "next_check": "Check whether it adds information beyond con1 and con9 before retaining it."
    },
    "account_fin": {
        "definition": "Has an account at a bank or another financial institution (constructed variable)",
        "valid_codes": "0=No; 1=Yes",
        "special_codes": "None observed",
        "eligibility": "Constructed variable; includes codebook-defined account criteria.",
        "status": "CORE_CANDIDATE",
        "reason": "Direct measure of formal financial access with complete coverage.",
        "next_check": "Review construction note, including the additional wage/transfer recipient cases."
    },
    "account_mob": {
        "definition": "Has a mobile money account (constructed from mobile money use)",
        "valid_codes": "0=No; 1=Yes",
        "special_codes": "None observed",
        "eligibility": "Constructed variable; verify how the codebook handles additional recipient cases.",
        "status": "CORE_CANDIDATE",
        "reason": "Captures mobile money access distinct from formal institution account access.",
        "next_check": "Verify missingness/universe and overlap with account_fin and account."
    },
    "anydigpayment": {
        "definition": "Made or received a digital payment (constructed variable)",
        "valid_codes": "0=No; 1=Yes",
        "special_codes": "None observed",
        "eligibility": "Constructed variable; verify full definition and universe.",
        "status": "CORE_CANDIDATE",
        "reason": "Broad summary measure of digital financial activity.",
        "next_check": "Avoid double-counting with merchantpay_dig and other component payment indicators."
    },
    "merchantpay_dig": {
        "definition": "Made a digital merchant payment",
        "valid_codes": "0=No; 1=Yes",
        "special_codes": "None observed",
        "eligibility": "Constructed variable; verify source-question universe.",
        "status": "CONDITIONAL",
        "reason": "Specific digital payment behaviour, but strongly overlaps anydigpayment.",
        "next_check": "Retain only if a distinct merchant-payment sub-indicator is justified."
    },
    "fin26a": {
        "definition": "Used a mobile phone or computer to make a bill payment in the past 12 months",
        "valid_codes": "1=Yes; 2=No",
        "special_codes": "3=Don't know; 4=Refused",
        "eligibility": "Asked only of respondents with a bank or mobile money account",
        "status": "CONDITIONAL",
        "reason": "Specific digital bill-payment behaviour.",
        "next_check": "Preserve account-holder eligibility; assess overlap with anydigpayment."
    },
    "fin26b": {
        "definition": "Bought something online for delivery in the past 12 months",
        "valid_codes": "1=Yes; 2=No",
        "special_codes": "3=Don't know; 4=Refused",
        "eligibility": "Asked only of respondents with a bank or mobile money account",
        "status": "CONDITIONAL",
        "reason": "Specific online purchasing behaviour relevant to digital financial usage.",
        "next_check": "Preserve account-holder eligibility; assess overlap with fin26a and anydigpayment."
    },
    "fin28": {
        "definition": "Made a digital domestic remittance",
        "valid_codes": "1=Yes; 2=No",
        "special_codes": "3=Don't know; 4=Refused",
        "eligibility": "Asked only of respondents who made a domestic remittance payment",
        "status": "RESERVED_CONDITIONAL",
        "reason": "Relevant only to domestic remittance senders; not a general usage indicator.",
        "next_check": "Use only in a separate eligible-subgroup analysis unless a defensible dimension design is established."
    },
    "fin29": {
        "definition": "Received a digital domestic remittance",
        "valid_codes": "1=Yes; 2=No",
        "special_codes": "3=Don't know; 4=Refused",
        "eligibility": "Asked only of respondents who received a domestic remittance payment",
        "status": "RESERVED_CONDITIONAL",
        "reason": "Relevant only to domestic remittance recipients; not a general usage indicator.",
        "next_check": "Use only in a separate eligible-subgroup analysis unless a defensible dimension design is established."
    },
    "con18": {
        "definition": "Has a PIN, password, or fingerprint lock on mobile phone",
        "valid_codes": "1=Yes; 2=No",
        "special_codes": "8=Don't know; 9=Refused",
        "eligibility": "Asked only of respondents with a mobile phone",
        "status": "CORE_CANDIDATE",
        "reason": "Direct measure of a basic device-protection practice.",
        "next_check": "Preserve phone-owner eligibility; do not interpret non-asked cases as no lock."
    },
    "con19": {
        "definition": "Can change mobile phone PIN/password without help",
        "valid_codes": "1=Yes; 2=No",
        "special_codes": "8=Don't know; 9=Refused",
        "eligibility": "Asked only of respondents who have a PIN/password on their mobile phone",
        "status": "CONDITIONAL",
        "reason": "Measures ability to manage a protection setting, but only among phone-lock users.",
        "next_check": "Do not treat respondents without a phone lock as unable to change it."
    },
    "con21": {
        "definition": "Received a scam call/SMS/text asking for money in the past 12 months",
        "valid_codes": "1=Yes; 2=No",
        "special_codes": "8=Don't know; 9=Refused",
        "eligibility": "Asked only of respondents with a mobile phone",
        "status": "CONDITIONAL",
        "reason": "Measures scam exposure, not protective capability.",
        "next_check": "Keep exposure conceptually separate from security practices such as con18."
    },
    "con22": {
        "definition": "Sent money to a person they did not know who asked for money",
        "valid_codes": "1=Yes; 2=No",
        "special_codes": "8=Don't know; 9=Refused",
        "eligibility": "Asked only of respondents who received a scam text/call",
        "status": "RESERVED_CONDITIONAL",
        "reason": "Victimisation follow-up with a narrow eligible population and very high missingness.",
        "next_check": "Do not use as a general-population indicator; consider separate eligible-subgroup analysis."
    },
    "con23": {
        "definition": "Received unwanted/offensive messages, photos, or videos on mobile phone in past 12 months",
        "valid_codes": "1=Yes; 2=No",
        "special_codes": "8=Don't know; 9=Refused",
        "eligibility": "Asked only of respondents with a mobile phone",
        "status": "CONDITIONAL",
        "reason": "Measures harmful digital exposure rather than a protective practice.",
        "next_check": "Keep as a separate exposure indicator; do not merge uncritically with con18/con19."
    },
    "saved": {
        "definition": "Personally saved or set aside money in the past year (constructed variable)",
        "valid_codes": "0=No; 1=Yes",
        "special_codes": "None observed",
        "eligibility": "Constructed variable; verify construction and full respondent universe.",
        "status": "CORE_CANDIDATE",
        "reason": "Broad measure of saving behaviour relevant to financial resilience.",
        "next_check": "Use as the primary saving candidate; avoid double-counting conditional saving sub-items."
    },
    "fin24a": {
        "definition": "Difficulty of coming up with emergency funds in the next 30 days",
        "valid_codes": "1=Very difficult; 2=Somewhat difficult; 3=No difficulty",
        "special_codes": "4=Don't know; 5=Refused",
        "eligibility": "Asked only of respondents who reported a main source of emergency funds (possible to obtain funds).",
        "status": "CORE_CANDIDATE",
        "reason": "Directly captures perceived ability to handle an emergency expense.",
        "next_check": "Preserve the eligible universe; do not equate non-asked cases with very difficult."
    },
    "fin24b": {
        "definition": "How long household could cover expenses if main source of income was lost",
        "valid_codes": "1=Less than 2 weeks; 2=About 1 month; 3=About 2 months; 4=More than 2 months",
        "special_codes": "5=Don't know; 6=Refused",
        "eligibility": "Check exact questionnaire routing before treating as universal; distinct from fin24a.",
        "status": "CORE_CANDIDATE",
        "reason": "Captures household financial buffer duration.",
        "next_check": "Confirm routing and respondent universe from questionnaire/data documentation."
    },
    "fin19": {
        "definition": "Made regular payments to an insurance agent or company",
        "valid_codes": "1=Yes; 2=No",
        "special_codes": "3=Don't know; 4=Refused",
        "eligibility": "No specific eligibility note appears immediately under fin19 in the codebook; verify dataset universe.",
        "status": "RESERVED",
        "reason": "Insurance participation may relate to resilience, but regular premium payment is not a direct measure of shock absorption.",
        "next_check": "Keep outside the core resilience set unless the conceptual framework explicitly justifies it."
    },
}

# Build one row for every variable in the focused validation output.
rows = []
for _, row in validation.iterrows():
    var = str(row["variable"])
    info = metadata.get(var, {})
    code_rows = codes[codes["variable"].astype(str) == var]
    observed_codes = " | ".join(
        f"{r.response_code} (n={int(r.frequency)})"
        for r in code_rows.itertuples(index=False)
        if str(r.response_code) != "<MISSING>"
    )
    rows.append({
        "dimension": row["dimension"],
        "variable": var,
        "non_missing": int(row["non_missing"]),
        "missing": int(row["missing"]),
        "missing_percent": float(row["missing_percent"]),
        "observed_codes_with_frequency": observed_codes,
        "codebook_definition": info.get("definition", "REQUIRES_MANUAL_VERIFICATION"),
        "valid_response_codes": info.get("valid_codes", "REQUIRES_MANUAL_VERIFICATION"),
        "dk_refused_codes": info.get("special_codes", "REQUIRES_MANUAL_VERIFICATION"),
        "eligibility_and_routing": info.get("eligibility", "REQUIRES_MANUAL_VERIFICATION"),
        "proposed_status": info.get("status", "REQUIRES_REVIEW"),
        "selection_justification": info.get("reason", ""),
        "required_next_check": info.get("next_check", ""),
        "final_approval": "PENDING",
        "review_note": "Do not score or impute at this stage."
    })

register = pd.DataFrame(rows)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
register.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("Stage 2I register created.")
print(f"Output: {OUTPUT_FILE}")
print(f"Variables: {len(register)}")
print("\nProposed status counts:")
print(register["proposed_status"].value_counts(dropna=False).to_string())
print("\nReminder: final_approval remains PENDING; no scores or preprocessing were performed.")
