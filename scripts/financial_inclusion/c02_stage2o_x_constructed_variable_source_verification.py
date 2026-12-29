"""Stage 2O-X source register and assessment readiness report generator."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/financial_inclusion/reports/40_constructed_variable_source_verification"
RAW = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
STAGE_W = ROOT / "outputs/financial_inclusion/reports/39_customer_assessment_form_specification"
PIPELINE = ROOT / "scripts/financial_inclusion/c02_stage2o_t_customer_profile_pipeline.py"
APP_REVIEW = "428_existing_fastapi_react_architecture_review.md"

CONSTRUCTED = ["internet_use", "account", "account_mob", "anydigpayment", "pay_utilities", "receive_wages", "receive_transfers", "domestic_remittances", "saved"]
EVIDENCE = {
 "internet_use": ("con24; con25", "con24 == 1 OR con25 == 1", "VERIFIED_EXACT_AND_RECONCILED", "Yes within 3 months; con25 is normally asked after con24=2; preserve non-substantive/missing states."),
 "account": ("acc24any; account_fin; account_mob", "Public naming script maps account = acc24any; local audit confirms account == account_fin==1 OR account_mob==1 (0 disagreements). Underlying acc24any recipe unavailable.", "OUTPUT_EQUALITY_VERIFIED_RECIPE_UNRESOLVED", "Account at a financial institution, mobile money, or both; do not infer the official acc24any recipe from the equality test."),
 "account_mob": ("acc24mob", "Public naming script maps account_mob = acc24mob; acc24mob questionnaire macro recipe is not available in local sources.", "UNRESOLVED_SOURCE_DEFINITION", "Broad codebook definition only; source inputs, response distinctions, and routing unresolved."),
 "anydigpayment": ("ts_digpay_imputed", "Public naming script maps anydigpayment = ts_digpay_imputed; imputation/macro recipe unavailable.", "UNRESOLVED_SOURCE_DEFINITION", "Broad definition is not an exact formula; do not replace with an OR over selected payment fields."),
 "pay_utilities": ("ts_util_dig; ts_util_cashonly; ts_util_any; wp14940", "case_when(ts_util_dig==1 -> 1; ts_util_cashonly==1 -> 2; ts_util_any==1 and first two ==0 -> 3; wp14940==2 -> 4; wp14940 in {3,4} -> 5; else NA)", "OUTPUT_FORMULA_VERIFIED_UPSTREAM_MACROS_UNRESOLVED", "Final category logic documented; exact item recipes and universes for ts_* macros unavailable."),
 "receive_wages": ("ts_wg_dig; ts_wg_cashonly; ts_wg_any; wp19507_r (fin32)", "case_when(ts_wg_dig==1 -> 1; ts_wg_cashonly==1 -> 2; ts_wg_any==1 and first two ==0 -> 3; fin32==2 -> 4; fin32 in {3,4} -> 5; else NA)", "OUTPUT_FORMULA_VERIFIED_UPSTREAM_MACROS_UNRESOLVED", "Final category logic documented; exact item recipes and universes for ts_* macros unavailable. Questionnaire response wording/codes in codebook; not enough to reconstruct macro inputs."),
 "receive_transfers": ("ts_gt_dig; ts_gt_cashonly; ts_gt_any; wp21386 (fin37)", "case_when(ts_gt_dig==1 -> 1; ts_gt_cashonly==1 -> 2; ts_gt_any==1 and first two ==0 -> 3; fin37==2 -> 4; fin37 in {3,4} -> 5; else NA)", "OUTPUT_FORMULA_VERIFIED_UPSTREAM_MACROS_UNRESOLVED", "Final category logic documented; exact item recipes and universes for ts_* macros unavailable."),
 "domestic_remittances": ("fin_SRrem_dig; fin_SRrem; wp19494_r (fin28); wp24018 (fh2); findex_q", "case_when(fin_SRrem_dig==1 -> 1; fin_SRrem==1 and fin_SRrem_dig==0 -> 2; fin28==2 and fh2==2 -> 3; findex_q != 5 and fin28 not in {1,2} and fh2 not in {1,2} -> 4; else NA)", "OUTPUT_FORMULA_VERIFIED_UPSTREAM_MACROS_UNRESOLVED", "Final logic is documented; the remittance macros, questionnaire universes, and edition/country routing are unresolved locally."),
 "saved": ("ts_anysavings", "Public naming script maps saved = ts_anysavings; macro recipe unavailable.", "UNRESOLVED_SOURCE_DEFINITION", "Codebook provides broad past-year definition; exact source item recipe and routing unavailable."),
}

def write(name, rows):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding="utf-8-sig")

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW, low_memory=False)
    # Preserve raw missing values: only compare where both sides are substantive.
    checks = []
    internet = raw.con24.eq(1) | raw.con25.eq(1)
    checks.append({"variable":"internet_use","n_raw":len(raw),"n_comparable":int(raw.internet_use.notna().sum()),"mismatches":int((internet.astype(int) != raw.internet_use.fillna(-1)).sum()),"status":"PASS" if (internet.astype(int) == raw.internet_use.fillna(-1)).all() else "FAIL","scope":"Previously verified formula; this repeat is a regression check only."})
    acct = raw.account_fin.eq(1) | raw.account_mob.eq(1)
    cm = raw.account.notna() & acct.notna()
    checks.append({"variable":"account","n_raw":len(raw),"n_comparable":int(cm.sum()),"mismatches":int((raw.loc[cm,'account'].astype(int) != acct.loc[cm].astype(int)).sum()),"status":"PASS_EQUALITY_ONLY" if (raw.loc[cm,'account'].astype(int) == acct.loc[cm].astype(int)).all() else "MISMATCH","scope":"Independent local Stage 2O-F equality check; does not verify the acc24any upstream recipe."})
    checks.append({"variable":"receive_wages","n_raw":len(raw),"n_comparable":0,"mismatches":"NOT_EVALUABLE","status":"UNRESOLVED","scope":"Naming script exposes ts_* macros but does not publish their upstream recipes; no speculative reconstruction performed."})
    for v in ["account_mob","anydigpayment","pay_utilities","receive_transfers","domestic_remittances","saved"]:
        checks.append({"variable":v,"n_raw":len(raw),"n_comparable":0,"mismatches":"NOT_EVALUABLE","status":"UNRESOLVED","scope":"Exact upstream construction cannot be reproduced from available raw fields and public naming-script outputs alone."})
    write("424_source_reconciliation_results.csv", checks)

    reg=[]; formulas=[]
    for v,(src,formula,status,route) in EVIDENCE.items():
        reg.append({"variable":v,"type":"constructed","public_source_names":src,"definition_or_evidence":formula,"verification_status":status,"field_ready":v=="internet_use","source_reference":"Global Findex 2025 codebook; World Bank Global Findex Microdata Variable Naming R script; local raw labelled microdata"})
        formulas.append({"variable":v,"source_variables":src,"formula_or_documented_logic":formula,"formula_status":status,"dk_refused_missing":"Preserve source categories and NA; final named outputs may combine DK/refusal (codes 5 / 4). Exact macro handling is unresolved where noted.","reproducible_from_local_raw":"Yes" if v=="internet_use" else ("Output-level equality only" if v=="account" else "No")})
    write("420_constructed_variable_source_register.csv", reg)
    qrows=[]
    for code,label,question,universe in [
      ("con24","Have you used the internet in the past 7 days?","Direct source response","Codebook questionnaire universe; no preceding gate documented"),
      ("con25","Have you used the internet in the past 3 months?","Direct source response","Normally asked if con24=2"),
      ("fin32 / wp19507_r","Wage receipt question, public output name fin32","Direct source response used in final category logic","Exact underlying wage-payment macro universe unresolved"),
      ("fin37 / wp21386","Government transfer receipt question, public output name fin37","Direct source response used in final category logic","Exact underlying digital/cash macro universes unresolved"),
      ("fin30 / wp14940","Utility payment question, public output name fin30","Question output identified; exact macro inputs unresolved","Exact utility-payment macro universe unresolved"),
      ("fin28 / wp21379_r; fh1 / wp19494_r; fh2 / wp24018","Remittance source items identified in public naming script","Question outputs identified; macro derivation unresolved","findex_q routing applies; exact local mapping unresolved"),
    ]: qrows.append({"source_variable":code,"question_or_evidence":question,"universe_and_routing":universe,"response_code_definition":"See Global Findex 2025 codebook; full verbatim question/code extraction is not included where the public artifacts do not settle macro inputs.","assessment_use":"UPSTREAM ONLY"})
    write("421_upstream_question_catalogue.csv", qrows)
    write("422_constructed_variable_formulas.csv", formulas)
    write("423_source_skip_logic.csv", [
      {"parent":"con24","condition":"con24=2","child":"con25","routing":"Ask internet use in past 3 months","not_asked":"NOT_ASKED; never recode to No","status":"DOCUMENTED"},
      {"parent":"ts_* payment macros","condition":"Macro-specific respondent universe","child":"pay_utilities / receive_wages / receive_transfers","routing":"Named macro conditionals documented by World Bank script; source questionnaire derivations unavailable","not_asked":"Preserve as not asked/missing; no zero fill","status":"UNRESOLVED_UPSTREAM"},
      {"parent":"findex_q, fin28, fh2","condition":"Country/questionnaire version and response routing","child":"domestic_remittances","routing":"Public final logic includes findex_q != 5 and raw response checks","not_asked":"Preserve source state; no imputation","status":"PARTIALLY_DOCUMENTED"},
    ])
    contract=[]
    direct=["con1","con9","con12","fin2","con18","con19","con21","con23","fin24a","fin24b"]
    for v in direct:
        contract.append({"input":v,"input_kind":"direct questionnaire response","field_readiness":"READY_WITH_DOCUMENTED_ROUTING" if v in {"con19","fin24a"} else "READY_SUBJECT_TO_CODEBOOK_WORDING_REVIEW","officer_enters":"source response code","scoring":"con1 contextual only; others existing Scenario A mappings"})
    for v in CONSTRUCTED:
        contract.append({"input":v,"input_kind":"constructed/derived","field_readiness":"READY_DERIVED" if v=="internet_use" else "BLOCKED_SOURCE_RECIPE","officer_enters":"upstream source questions only after exact item universe/formula documented; never enter constructed score directly","scoring":"unchanged approved Scenario A contract"})
    contract.append({"input":"response state envelope","input_kind":"response-state metadata","field_readiness":"REQUIRED","officer_enters":"record DK, refused, not applicable, not asked, missing distinctly","scoring":"project to None only at existing scorer boundary"})
    write("425_assessment_input_contract.csv", contract)
    write("426_unresolved_source_blockers.csv", [{"variable":v,"blocker":"Exact upstream question recipe and/or routing not established from codebook, raw labelled columns, local construction scripts, or public naming script.","impact":"Cannot safely design visible officer questions or reproduce all response states.","next_evidence_needed":"World Bank reproducibility-package questionnaire-level source/macro definitions and country/version routing, or an authoritative complete construction specification."} for v in CONSTRUCTED if v!="internet_use"])

    summary={"stage":"2O-X","status":"ASSESSMENT_CONTRACT_NOT_FIELD_READY","raw_rows":len(raw),"raw_columns":raw.shape[1],"constructed_variables":len(CONSTRUCTED),"verified_exact_constructs":["internet_use"],"output_formula_documented_but_upstream_macros_unresolved":["pay_utilities","receive_wages","receive_transfers","domestic_remittances"],"unresolved_source_definitions":["account","account_mob","anydigpayment","pay_utilities","receive_wages","receive_transfers","domestic_remittances","saved"],"internet_use_formula":"con24 == 1 OR con25 == 1","internet_use_mismatches":checks[0]["mismatches"],"account_union_equality_mismatches":checks[1]["mismatches"],"con1":"contextual only; excluded from Scenario A scoring","schema_changed":False,"field_ready":False,"scoring_or_model_changes":False,"next_stage":"Obtain authoritative upstream macro recipes and routing; revise form contract from those sources, then implement Component 02 in existing React/FastAPI application."}
    (OUT/"427_stage2ox_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (OUT/APP_REVIEW).write_text("""# Existing FastAPI and React architecture review\n\n## Current application\n\n- FastAPI entry point: `frontend/api/server.py`; it initializes the database and registers the application routers. Existing routers include banking, credit risk, financial capability, and financial inclusion. The financial-inclusion router is `frontend/api/routes_financial_inclusion.py`. Its handlers currently call legacy profiling/loading functions directly; a dedicated Component 02 service layer is not present.\n- React entry point: `frontend/web/src/main.tsx`, rendering `App.tsx`. Routing uses React Router v6 (`react-router-dom`). The Vite development setup is in `frontend/web/dev.mjs`; `vite.config.ts` proxies `/api` and `/assets` to FastAPI.\n- Global navigation and shell: `frontend/web/src/components/DashboardLayout.tsx`, including the sidebar route list. Existing reusable UI includes `PageHeader`, `MetricCard`, `DataTable`, and `AssessmentProgressBar`; styling uses Tailwind and shared rules in `frontend/web/src/index.css`.\n- Component 01 is the applicant assessment flow at `/applicant-assessment?flow=assessment`. It links to `/financial-inclusion?flow=assessment`; `FinancialInclusionPage.tsx` is the existing Step 2 screen.\n- Results move between React pages through `LoanCaseContext.tsx` and local storage, with optional persistence of assessment summaries through banking case endpoints. The current FI path stores a summary, not a complete response/state envelope. The old FI page/API still use a small legacy field set and legacy profiling functions; they are not wired to the 19-input Scenario A customer pipeline.\n- Legacy Streamlit pages remain under `frontend/`, but the requested product work belongs in the existing React/FastAPI application.\n\n## Proposed Component 02 structure (architecture only)\n\nKeep the global `DashboardLayout` and React Router. Treat Component 02 as Step 2 after Component 01 and provide a shared Component 02 shell with these child views: Customer Assessment Form, Financial Inclusion Overview, Five-Dimension Insights, Customer Inclusion Profile, Inclusion Gaps, SHAP Explanations, Recommendations, and Assessment History. Preserve the existing visual components and Tailwind conventions. The assessment response should carry a random assessment reference, form/scoring/model versions, raw response codes, and explicit `DK`, `REFUSED`, `NOT_APPLICABLE`, `NOT_ASKED`, and `MISSING` states. Keep identity data in the bank-controlled identity store, separate from analytical inputs and outputs.\n\nFor a later implementation stage, add a Component 02 API/service boundary behind the existing FastAPI app. The service should validate the versioned input contract, call the approved Scenario A scorer and K-Means predictor, then call existing SHAP and rule-based recommendation components while retaining their documented limitations. Keep these outputs as decision support; do not make credit or loan decisions. The current evidence does not support implementation of a field form until constructed-source blockers are resolved.\n\n## Scope boundary\n\nThis stage documents architecture only. It does not add routes, endpoints, service code, or a new frontend.\n""",encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__ == "__main__":
    main()
