"""
Stage 2O-D — Final Focused Feature Selection (34-candidate register)

Creates a transparent, editable recommendation register from the existing
34-variable register and Stage 2O-B evaluation. It does not scan the full
dataset, add variables, recode, impute, or train models.

IMPORTANT:
- Decisions are recommendations for researcher review, not automatic approvals.
- "Conditional retain" means use only within the verified eligible universe or
  in a separately defined conditional sub-analysis.
- "Hold" means do not include in the primary feature matrix until the issue is
  resolved.
- 5D_k5 baseline is not modified.

Run from repository root:
python scripts/financial_inclusion/c02_stage2o_d_final_feature_selection.py
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REGISTER = ROOT / "outputs/financial_inclusion/reports/01_data_preparation/fi_indicator_selection_register.csv"
EVALUATION = ROOT / "outputs/financial_inclusion/reports/07_focused_34_feature_evaluation/81_stage2o_b_focused_34_candidate_evaluation.csv"
PAIR_DIAG = ROOT / "outputs/financial_inclusion/reports/08_redundancy_conditional_assessment/90_stage2o_c_targeted_pair_diagnostics.csv"
STAGE2_DIR = ROOT / "outputs/financial_inclusion/reports/05_conditional_feature_expansion"
OUT = ROOT / "outputs/financial_inclusion/reports/09_final_feature_selection"

# Proposed decisions. These are explicit and editable, not learned from a
# statistical threshold. The rationale explains the conceptual judgement.
DECISIONS = {
    # Connectivity
    "con1": ("KEEP_CORE", "Direct measure of mobile-phone ownership; foundational connectivity indicator.", "All respondents; preserve original documented coding."),
    "con9": ("CONDITIONAL_RETAIN", "Phone type adds smartphone/basic-phone distinction beyond ownership.", "Phone owners only; use only where phone-owner question is available."),
    "con12": ("CONDITIONAL_RETAIN", "Phone-use frequency adds intensity information beyond ownership/type.", "Phone owners and module-covered economies only."),
    "con13": ("EXCLUDE_PRIMARY", "Only 1.199% overall non-missing; very narrow follow-up universe and weak suitability for the main cross-economy feature matrix.", "Do not use in primary feature matrix; retain audit trail only."),
    "con24": ("HOLD", "Codes 3 and 4 conflict with the documented codebook values; meanings are unresolved.", "Do not use until authoritative coding clarification is obtained; do not recode."),
    "con25": ("CONDITIONAL_RETAIN", "Past-three-month internet-use follow-up captures a different question path/reference period and can add information beyond the constructed internet_use indicator.", "Respondents routed to this follow-up (reported no internet use in past 7 days); analyse within this universe."),
    "con26": ("CONDITIONAL_RETAIN", "Frequency adds intensity among internet users, but is only available in a subset of economies.", "Internet users in economies where the item was fielded; document coverage."),
    "internet_use": ("KEEP_CORE", "Complete constructed indicator of internet use in the past three months across 140 economies; strong broad connectivity measure.", "All respondents; retain source column name and existing 0/1 coding."),
    # Financial Access
    "account": ("KEEP_CORE", "Broad account ownership measure covering financial-institution and mobile-money accounts; primary access indicator.", "All respondents; retain documented 0/1 coding."),
    "account_fin": ("KEEP_CORE", "Distinguishes financial-institution account/debit-card access from the broader account union; high overlap is expected but the construct is meaningful.", "All respondents; interpret alongside account, not as an independent duplicate."),
    "account_mob": ("CONDITIONAL_RETAIN", "Captures mobile-money access, a distinct access channel; coverage is limited to 80 economies.", "Use only where the variable is fielded; report economy coverage and do not interpret unavailable values as No."),
    "dig_account": ("CONDITIONAL_RETAIN", "Captures an account used for digital payments; adds digital enablement beyond simple ownership.", "Use only where observed and within the documented question universe; assess overlap with fin3."),
    "fin2": ("KEEP_CORE", "Debit/ATM card ownership is a distinct access instrument and has complete observed coverage.", "All respondents; preserve original categorical response codes until preprocessing rules are approved."),
    # Digital Financial Usage
    "anydigpayment": ("KEEP_CORE", "Broad digital-payment participation measure; suitable as the main usage indicator.", "Use only where available; 98-economy coverage and structural missingness must be documented."),
    "merchantpay_dig": ("CONDITIONAL_RETAIN", "Adds a specific merchant-payment behaviour beyond the broad any-digital-payment measure.", "Use where available; do not treat missing as No."),
    "pay_utilities": ("CONDITIONAL_RETAIN", "Captures digital/account-based utility payment behaviour, but depends on payment/question availability.", "Respondents/economies where utility-payment item is applicable and fielded."),
    "domestic_remittances": ("CONDITIONAL_RETAIN", "Captures channel used for domestic remittances and has broader observed economy coverage than several other transaction-channel items.", "Use only where the remittance question applies and is fielded."),
    "receive_wages": ("CONDITIONAL_RETAIN", "Captures wage-payment channel; distinct use case but limited to economies where the item is fielded.", "Wage recipients in economies where the item is fielded."),
    "receive_transfers": ("CONDITIONAL_RETAIN", "Captures government-transfer payment channel; distinct use case with conditional applicability.", "Government-transfer recipients in economies where the item is fielded."),
    "receive_pensions": ("HOLD", "Potentially informative but restricted to pension recipients and same narrow 90-economy module coverage as several transaction-channel variables; defer to avoid overloading the main feature set.", "Consider only in a pension-recipient subgroup analysis after coverage and eligibility are documented."),
    "receive_agriculture": ("HOLD", "Potentially informative but highly population-specific and shares the limited transaction-channel module coverage.", "Consider only for an agriculture-payment subgroup analysis."),
    "fin3": ("CONDITIONAL_RETAIN", "Measures use of card/phone to access a financial-institution account; conceptually useful but restricted to financial-institution account owners.", "Financial-institution account owners only; do not combine its missingness with the full sample."),
    "fin26a": ("HOLD", "Online bill-payment behaviour is relevant, but Stage 2M found valid responses outside the account-holder union; eligibility interpretation remains unresolved.", "Do not include until outside-account valid responses and questionnaire universe are reconciled."),
    "fin26b": ("HOLD", "Online purchasing is relevant, but Stage 2M found valid responses outside the account-holder union; do not impose fin24a-style or account-holder routing without evidence.", "Do not include until outside-account valid responses and questionnaire universe are reconciled."),
    # Digital Safety
    "con18": ("CONDITIONAL_RETAIN", "Phone lock/PIN protection is a direct protective-security behaviour; high overall missingness reflects phone-owner/module universe.", "Phone owners in economies where module is available."),
    "con19": ("CONDITIONAL_RETAIN", "Ability to change phone security credential adds a distinct digital self-protection capability.", "Only respondents with a phone PIN/password; use conditional subgroup or carefully defined eligible-universe feature."),
    "con21": ("CONDITIONAL_RETAIN", "Scam-call/text exposure is an important digital-risk indicator; code direction must be interpreted as exposure, not protection.", "Phone owners in economies where module is available."),
    "con22": ("CONDITIONAL_RETAIN", "Sending money to a scammer is a consequential risk outcome; low pooled availability is explained by its nested follow-up universe, with high coverage inside the parent universe in Stage 2M.", "Only respondents who received a scam call/text asking for money; retain as a nested conditional indicator."),
    "con23": ("CONDITIONAL_RETAIN", "Unwanted/offensive content exposure is a distinct digital-safety risk dimension.", "Phone owners in economies where module is available."),
    # Financial Resilience
    "saved": ("KEEP_CORE", "Saving behaviour is a meaningful financial-buffer indicator.", "Use where available; document coverage and do not convert missing to No."),
    "borrowed": ("HOLD", "Borrowing alone has ambiguous resilience direction (can indicate access or financial stress); not suitable as a standalone positive resilience score.", "Use only with borrowing-source/purpose context or as a separate descriptive variable."),
    "fin24": ("KEEP_CORE", "Main source of emergency money provides a direct measure of emergency financial coping capacity.", "Use the documented response categories; distinguish could-not-raise-money responses from sources."),
    "fin24a": ("CONDITIONAL_RETAIN", "Difficulty raising emergency funds adds a direct resilience dimension; Stage 2M verified its conditional universe.", "Only respondents who said emergency funds could be raised; preserve the documented fin24 routing."),
    "fin24b": ("KEEP_CORE", "Duration household can cover expenses after income loss is a direct financial-buffer measure; do not apply fin24a's routing condition to it.", "Use its own documented question universe; not restricted to fin24=1–6."),
}

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--register",type=Path,default=REGISTER)
    p.add_argument("--evaluation",type=Path,default=EVALUATION)
    p.add_argument("--pair-diagnostics",type=Path,default=PAIR_DIAG)
    p.add_argument("--output-dir",type=Path,default=OUT)
    return p.parse_args()

def main():
    a=parse_args()
    for p in [a.register,a.evaluation,a.pair_diagnostics]:
        if not p.exists():
            raise FileNotFoundError(f"Required input not found: {p}")
    a.output_dir.mkdir(parents=True,exist_ok=True)

    reg=pd.read_csv(a.register,low_memory=False)
    ev=pd.read_csv(a.evaluation,low_memory=False)
    pairs=pd.read_csv(a.pair_diagnostics,low_memory=False)

    if "variable" not in reg.columns:
        raise ValueError("Register must contain a 'variable' column.")
    reg["variable_key"]=reg["variable"].astype(str).str.strip().str.lower()

    missing_map=sorted(set(reg["variable_key"])-set(DECISIONS))
    extra_map=sorted(set(DECISIONS)-set(reg["variable_key"]))
    if missing_map or extra_map:
        raise ValueError(f"Decision map/register mismatch. Missing decisions={missing_map}; not in register={extra_map}")

    dec=reg.copy()
    decs=dec["variable_key"].map(DECISIONS)
    dec["recommended_decision"]=[x[0] for x in decs]
    dec["decision_rationale"]=[x[1] for x in decs]
    dec["eligible_population_and_usage_rule"]=[x[2] for x in decs]
    dec["approved_for_primary_feature_matrix"]=dec["recommended_decision"].eq("KEEP_CORE")
    dec["candidate_for_conditional_analysis"]=dec["recommended_decision"].eq("CONDITIONAL_RETAIN")
    dec["researcher_confirmation"]="PENDING"
    dec["researcher_final_decision"]="PENDING"
    dec["researcher_notes"]=""

    # Bring in measured coverage from Stage 2O-B, when available.
    diag_cols=[c for c in ["variable","nonmissing_percent","missing_percent","economies_with_any_nonmissing","observed_top_codes","stage2o_review_flags"] if c in ev.columns]
    if diag_cols:
        dec=dec.drop(columns=[c for c in diag_cols if c!="variable" and c in dec.columns],errors="ignore").merge(
            ev[diag_cols].drop_duplicates("variable"),on="variable",how="left"
        )

    dec.to_csv(a.output_dir/"100_stage2o_d_final_34_feature_decisions.csv",index=False)

    selected=dec[dec["recommended_decision"].isin(["KEEP_CORE","CONDITIONAL_RETAIN"])].copy()
    selected.to_csv(a.output_dir/"101_stage2o_d_proposed_selected_features.csv",index=False)

    summary=(dec.groupby(["dimension","recommended_decision"],dropna=False)
             .agg(feature_count=("variable","nunique")).reset_index())
    summary.to_csv(a.output_dir/"102_stage2o_d_selection_summary.csv",index=False)

    pair_review=pairs.copy()
    pair_review["selection_interpretation"]="Descriptive association only; use the feature rationales and question universes before excluding either feature."
    pair_review.to_csv(a.output_dir/"103_stage2o_d_pair_review_with_selection_notes.csv",index=False)

    counts=dec["recommended_decision"].value_counts().to_dict()
    report=[
        "# Stage 2O-D — Proposed Final Feature Selection",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Scope",
        "- Decision pool: existing 34-variable register only.",
        "- No additional candidates added.",
        "- No raw-data recoding, imputation or model training.",
        "- Stage 2M/2N evidence reused; no routing diagnostics rerun.",
        "- Existing 5D_k5 baseline is not modified.",
        "",
        "## Proposed decisions",
        *[f"- {k}: {v}" for k,v in sorted(counts.items())],
        f"- Proposed selected pool (core + conditional): {len(selected)} features.",
        f"- Core primary feature candidates: {int(dec['approved_for_primary_feature_matrix'].sum())}.",
        f"- Conditional-analysis candidates: {int(dec['candidate_for_conditional_analysis'].sum())}.",
        "",
        "## Decision interpretation",
        "- KEEP_CORE: proposed for the main dimension representation, subject to researcher confirmation.",
        "- CONDITIONAL_RETAIN: useful only within the documented eligible population or a separate conditional analysis; do not fill structural missingness with No.",
        "- HOLD: exclude from the primary matrix until the named issue or scope concern is resolved.",
        "- EXCLUDE_PRIMARY: not suitable for the main matrix; retain the audit record.",
        "",
        "## Important unresolved issues",
        "- con24 codes 3 and 4 remain unresolved; do not recode.",
        "- fin26a and fin26b remain on hold pending explanation of valid responses outside the account-holder union.",
        "- con22 is nested under con21; its low overall response rate is not treated as ordinary nonresponse.",
        "- fin24a follows its own verified conditional route; fin24b does not inherit that route.",
        "- Borrowing is not automatically interpreted as positive resilience.",
        "",
        "## Summary by dimension and decision",
        summary.to_markdown(index=False),
        "",
        "## Required researcher review",
        "Confirm each recommendation in 100_stage2o_d_final_34_feature_decisions.csv. "
        "After confirmation, freeze the selected feature register and separately define "
        "the eligible-population strategy for conditional indicators before preprocessing.",
    ]
    (a.output_dir/"104_stage2o_d_run_report.md").write_text("\n".join(report),encoding="utf-8")
    run={
        "stage":"2O-D",
        "source_pool":"existing 34 candidate register only",
        "candidate_count":int(len(dec)),
        "proposed_selected_core_plus_conditional":int(len(selected)),
        "decision_counts":{str(k):int(v) for k,v in counts.items()},
        "new_candidates_added":0,
        "recoding":False,"imputation":False,"model_training":False,
        "baseline_5D_k5_modified":False,
        "researcher_confirmation_required":True,
        "output_dir":str(a.output_dir.resolve())
    }
    (a.output_dir/"105_stage2o_d_run_summary.json").write_text(json.dumps(run,indent=2),encoding="utf-8")
    print("Stage 2O-D completed.")
    print(f"Original candidates: {len(dec)}")
    print(f"Proposed core + conditional: {len(selected)}")
    print("Decision counts:",counts)
    print("Output:",a.output_dir.resolve())

if __name__=="__main__":
    main()
