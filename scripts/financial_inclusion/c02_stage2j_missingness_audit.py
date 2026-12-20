"""
C02 Stage 2J: Missingness profile and handling specification

Purpose:
- Inspect the 21 selected C02 variables in the original raw microdata.
- Separate observed valid responses, DK codes, Refused codes, and blank/missing values.
- Produce a proposed handling specification for review.
- Do NOT impute values, calculate scores, or overwrite source data.

Run from repository root:
python scripts/financial_inclusion/c02_stage2j_missingness_audit.py
"""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = ROOT / "data" / "financial_inclusion" / "raw" / "findex_microdata_2025_labelled_update112425.csv"
REGISTER_FILE = (
    ROOT / "outputs" / "financial_inclusion" / "reports"
    / "05_conditional_feature_expansion" / "29_c02_feature_selection_decisions.csv"
)
OUT_DIR = (
    ROOT / "outputs" / "financial_inclusion" / "reports"
    / "05_conditional_feature_expansion"
)

PROFILE_OUT = OUT_DIR / "30_missingness_profile.csv"
SPEC_OUT = OUT_DIR / "31_missingness_handling_specification.csv"

if not RAW_FILE.exists():
    raise FileNotFoundError(f"Raw dataset not found: {RAW_FILE}")
if not REGISTER_FILE.exists():
    raise FileNotFoundError(f"Feature-selection register not found: {REGISTER_FILE}")

register = pd.read_csv(REGISTER_FILE)
raw = pd.read_csv(RAW_FILE, low_memory=False)

# Exact special codes are variable-specific. Do not generalize one code
# scheme to all variables.
special_codes = {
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

# Proposed routing notes from the reviewed codebook. These are used as
# review notes only; this script does not infer eligibility from them.
routing_notes = {
    "con1": "General item; confirm exact questionnaire universe.",
    "internet_use": "User confirmed internet and internet_use are the same variable.",
    "con9": "Phone owners only.",
    "con12": "Phone owners only.",
    "account_fin": "Constructed variable; verify construction and universe.",
    "account_mob": "Constructed variable; verify construction and universe.",
    "anydigpayment": "Constructed variable; verify component questions and universe.",
    "merchantpay_dig": "Constructed variable; verify component questions and universe.",
    "fin26a": "Bank or mobile-money account holders only.",
    "fin26b": "Bank or mobile-money account holders only.",
    "fin28": "Domestic remittance senders only.",
    "fin29": "Domestic remittance recipients only.",
    "con18": "Phone owners only.",
    "con19": "Respondents with a phone lock only.",
    "con21": "Phone owners only.",
    "con22": "Respondents who received a scam call/message only.",
    "con23": "Phone owners only.",
    "saved": "Constructed variable; verify construction and universe.",
    "fin24a": "Respondents reporting a main source of emergency funds only.",
    "fin24b": "Confirm exact questionnaire universe before classifying blank values.",
    "fin19": "Verify universe; reserved from the current core shortlist.",
}

profiles = []
specs = []

for _, r in register.iterrows():
    var = str(r["variable"])
    if var not in raw.columns:
        profiles.append({
            "variable": var,
            "status": "COLUMN_NOT_FOUND",
            "total_rows": len(raw),
        })
        continue

    s = raw[var]
    numeric = pd.to_numeric(s, errors="coerce")
    codes = special_codes.get(var, {"dk": [], "refused": []})

    dk_mask = numeric.isin(codes["dk"])
    refused_mask = numeric.isin(codes["refused"])
    blank_mask = s.isna()
    observed_mask = ~(dk_mask | refused_mask | blank_mask)

    profiles.append({
        "variable": var,
        "total_rows": len(raw),
        "valid_or_other_observed_n": int(observed_mask.sum()),
        "dont_know_n": int(dk_mask.sum()),
        "refused_n": int(refused_mask.sum()),
        "blank_missing_n": int(blank_mask.sum()),
        "dont_know_percent": round(dk_mask.mean() * 100, 3),
        "refused_percent": round(refused_mask.mean() * 100, 3),
        "blank_missing_percent": round(blank_mask.mean() * 100, 3),
        "routing_note": routing_notes.get(var, "Verify routing."),
        "note": "Observed includes valid responses and any unexpected codes; inspect unexpected codes separately."
    })

    specs.append({
        "dimension": r.get("dimension", ""),
        "variable": var,
        "selection_group": r.get("recommended_selection_group", ""),
        "routing_note": routing_notes.get(var, "Verify routing from codebook/questionnaire."),
        "dk_codes_to_convert_to_nan": ",".join(map(str, codes["dk"])) if codes["dk"] else "None listed",
        "refused_codes_to_convert_to_nan": ",".join(map(str, codes["refused"])) if codes["refused"] else "None listed",
        "blank_value_rule": "Keep as NaN; do not replace with No/0.",
        "structural_missing_rule": "Keep as NaN; add NOT_ASKED/NOT_ELIGIBLE flag only after parent routing is verified.",
        "dk_rule": "Convert to NaN in analysis copy; retain separate DK flag.",
        "refused_rule": "Convert to NaN in analysis copy; retain separate REFUSED flag.",
        "imputation_rule": "No imputation at this stage.",
        "scoring_rule": "No dimension scoring at this stage.",
        "approval_status": "PENDING_ROUTING_VERIFICATION",
        "review_required": "Verify all observed codes and exact eligible universe against codebook/questionnaire."
    })

OUT_DIR.mkdir(parents=True, exist_ok=True)
pd.DataFrame(profiles).to_csv(PROFILE_OUT, index=False, encoding="utf-8-sig")
pd.DataFrame(specs).to_csv(SPEC_OUT, index=False, encoding="utf-8-sig")

print("Stage 2J missingness audit completed.")
print(f"Raw rows: {len(raw):,}")
print(f"Selected variables processed: {len(specs)}")
print(f"Profile: {PROFILE_OUT}")
print(f"Handling specification: {SPEC_OUT}")
print("\nNo values were imputed or changed. No scores were calculated.")
print("Important: structural missingness is NOT automatically inferred; routing must be verified.")


