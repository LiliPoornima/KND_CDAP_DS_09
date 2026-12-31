"""Build Stage 2O-Y source inventory, formula register, and final contract."""
from pathlib import Path
import hashlib
import json
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "data/financial_inclusion/reference/world_bank_source_materials"
OUT = ROOT / "outputs/financial_inclusion/reports/41_authoritative_source_recovery"
RAW = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
W_REPORT = ROOT / "outputs/financial_inclusion/reports/40_constructed_variable_source_verification"
CODE = REF / "extracted_public_code"
DOWNLOAD_DATE = "2026-12-29"

SOURCES = [
 ("2025 Global Findex Questionnaire","https://microdata.worldbank.org/catalog/7860/download/351896","findex_2025_questionnaire.pdf","PUBLIC_DOWNLOADED"),
 ("2025 Global Findex Questionnaire: Connectivity Module","https://microdata.worldbank.org/catalog/7860/download/356084","findex_2025_connectivity_questionnaire.pdf","PUBLIC_DOWNLOADED"),
 ("Indicator Mapping by Economy","https://microdata.worldbank.org/catalog/7860/download/351897","indicator_mapping_by_economy_2025.xlsx","PUBLIC_DOWNLOADED"),
 ("Global Findex Microdata Variable Naming Script","https://microdata.worldbank.org/catalog/7860/download/351894","global_findex_microdata_variable_naming_script.R","PUBLIC_DOWNLOADED"),
 ("Global Findex 2025 Reproducibility package","https://reproducibility.worldbank.org/catalog/299/download/912/FR_WLD_2025_361.zip","global_findex_2025_reproducibility.zip","PUBLIC_DOWNLOADED_ZIP_RESTRICTED_INPUT_DATA"),
 ("Reproducibility package README","https://reproducibility.worldbank.org/catalog/299/download/910/README.pdf","reproducibility_readme.pdf","PUBLIC_DOWNLOADED"),
]

VARS = {
 "internet_use": ("internet", "con24; con25", "1 if con24=1 OR con25=1; 0 if neither is 1, following the approved already-reconciled construction. Preserve DK/refusal/missing values at source boundary.", "BACKEND_DERIVED_VERIFIED", "verified baseline from Stage 2O-W/X: 144090 records, 0 mismatches"),
 "account": ("account", "acc24any; acc24fin; acc24mob; i24; m24", "acc24any: 1 if acc24fin=1 OR acc24mob=1; 0 if both are not 1 and mobile eligibility m24=1, or acc24fin is not 1 and financial-institution eligibility i24=1; otherwise NA.", "CONSTRUCTED_FORMULA_VERIFIED", "account output compared with OR of labelled account_fin/account_mob: 144090 comparable, 0 mismatches; this is output-layer verification, while the official AD_2024.R formula confirms construction."),
 "account_mob": ("account_mob", "acc24mob; m24; wp19480_r_f; wp19517_r; wp19509_r; wp19524", "1 when m24=1 and any mobile-account signal is 1 (Fin12 filtered account, government payment to mobile, wage to mobile, agriculture payment to mobile); 0 when m24=1 and none is 1; otherwise NA.", "CONSTRUCTED_FORMULA_VERIFIED", "official formula recovered; public labelled microdata lacks the raw WP inputs and m24 flag, so component-level reproduction is unavailable"),
 "anydigpayment": ("anydigpayment", "ts_digpay_imputed; fin_digpay; fin_digpay_make_q5; fin3_all; ts_merpaydig_acc; fin_digpay_receive", "ts_digpay_imputed: for findex_q=5, 1 if fin_digpay_make_q5 OR fin3_all OR ts_merpaydig_acc is 1, else 0; otherwise ts_digpay. ts_digpay is 1 for the documented digital-payment construction, 0 for eligible non-Q5 2024 cases without it, otherwise NA.", "CONSTRUCTED_FORMULA_VERIFIED", "formula documented in Constructed_Variables.R and Time_Series_Variables.R; source items are not all present in the public labelled CSV, so no independent full formula reconciliation"),
 "pay_utilities": ("pay_utilities", "ts_util_dig; ts_util_cashonly; ts_util_any; wp14940", "1 if digital utility payment=1; else 2 if cash-only=1; else 3 if utility payment=1 and neither digital nor cash-only; else 4 if WP14940=2; else 5 if WP14940 in {3,4}; else NA.", "CONSTRUCTED_FORMULA_VERIFIED", "final category and 2024 digital/cash/any macro formulas are official; underlying questionnaire variables are described in 2025 naming script and questionnaire"),
 "receive_wages": ("receive_wages", "ts_wg_dig; ts_wg_cashonly; ts_wg_any; wp19507_r", "1 if digital=1; else 2 if cash-only=1; else 3 if any=1 and digital=0 and cash-only=0; else 4 if WP19507_R=2; else 5 if WP19507_R in {3,4}; else NA.", "UNRESOLVED_SOURCE_DEFINITION", "The official naming script references ts_wg_* macros, but those definitions were not found in the downloaded public package. FIN32/FIN34 questions are documented, but the full exact construction cannot be confirmed."),
 "receive_transfers": ("receive_transfers", "ts_gt_dig; ts_gt_cashonly; ts_gt_any; wp21386", "1 if digital=1; else 2 if cash-only=1; else 3 if any=1 and digital=0 and cash-only=0; else 4 if WP21386=2; else 5 if WP21386 in {3,4}; else NA.", "UNRESOLVED_SOURCE_DEFINITION", "The official naming script references ts_gt_* macros, but those definitions were not found in the downloaded public package. FIN37/FIN39 questionnaire wording and routes are documented, but the exact macro construction is not."),
 "domestic_remittances": ("domestic_remittances", "fin_SRrem_dig; fin_SRrem; fin_Srem; fin_Rrem; wp19494_r; wp21379_r; wp24018; wp21381_r; findex_q", "1 if sent/received digitally=1; else 2 if sent/received any=1 and digital=0; else 3 if WP19494_R=2 AND WP24018=2; else 4 if findex_q!=5 and neither source response is 1 or 2; else NA.", "CONSTRUCTED_FORMULA_VERIFIED", "exact formula and macro recipes documented in Constructed_Variables.R; full raw reproduction not possible because findex_q and original WP variables are absent from labelled CSV"),
 "saved": ("saved", "ts_anysavings; wp15165_r; wp21375_r; wp19486_r; wp21374_r; wp14914_r", "For 2024: 1 if any of the five listed source questions equals 1; 0 for the 2024 survey wave if no listed response equals 1; NA outside documented survey coverage. Preserve unavailable source responses as distinct states for a new form.", "CONSTRUCTED_FORMULA_VERIFIED", "independently reconstructed on all nonmissing labelled rows: 102954 eligible/comparable, 0 mismatches; 41136 excluded because target is missing"),
}

DIRECT = {
 "con1":("CONTEXT_ONLY","Have a mobile phone; context only and excluded from Scenario A."),
 "con9":("DIRECT_QUESTION_VERIFIED","Phone type; conditional on mobile-phone ownership."),
 "con12":("DIRECT_QUESTION_VERIFIED","Mobile-phone use frequency; conditional on mobile-phone ownership."),
 "fin2":("DIRECT_QUESTION_VERIFIED","Personally has a debit/ATM card; codes 1 Yes, 2 No, 3 DK, 4 Refused."),
 "con18":("DIRECT_QUESTION_VERIFIED","Phone has lock; conditional on mobile-phone ownership."),
 "con19":("DIRECT_QUESTION_VERIFIED","Can change phone PIN/password without help; ask only if con18=1."),
 "con21":("DIRECT_QUESTION_VERIFIED","Scam call/text exposure; conditional on mobile-phone ownership."),
 "con23":("DIRECT_QUESTION_VERIFIED","Unwanted/offensive message exposure; conditional on mobile-phone ownership."),
 "fin24a":("DIRECT_QUESTION_VERIFIED","Difficulty raising emergency funds; ask only if fin24 in 1..6."),
 "fin24b":("DIRECT_QUESTION_VERIFIED","Household expense coverage after income loss; total sample."),
}

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def csv(name, rows):
    pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding="utf-8-sig")

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source_rows=[]
    for title,url,file,status in SOURCES:
        p=REF/file
        source_rows.append({"title":title,"source_url":url,"download_date":DOWNLOAD_DATE,"local_file":str(p.relative_to(ROOT)),"bytes":p.stat().st_size,"sha256":sha(p),"access_status":status})
    # The specified F1 dictionary is a US economy data dictionary page, not a separate downloadable global source.
    source_rows.append({"title":"Global Findex 2025 F1 data dictionary reference (USA edition page)","source_url":"https://microdata.worldbank.org/catalog/7994/data-dictionary/F1","download_date":DOWNLOAD_DATE,"local_file":"web-only reference; not downloaded","bytes":"","sha256":"","access_status":"PUBLIC_WEB_REFERENCE_USA_CATALOG; global field list includes 199 variables"})
    csv("430_world_bank_source_inventory.csv",source_rows)

    register=[]
    for v,(indicator,upstream,formula,status,recon) in VARS.items():
        register.append({"variable":v,"official_indicator_name":indicator,"upstream_source_items":upstream,"official_formula_or_logic":formula,"formula_provenance":"official public World Bank code" if v!="internet_use" else "approved official construction plus prior raw-data reconciliation","raw_microdata_status":recon,"final_input_status":status,"remaining_uncertainty":"See formula/reconciliation evidence; official internal macro inputs are absent for some indicators." if status=="UNRESOLVED_SOURCE_DEFINITION" else "Source-level item reproduction may be limited by public labelled dataset."})
    for v,(status,detail) in DIRECT.items():
        register.append({"variable":v,"official_indicator_name":v,"upstream_source_items":v,"official_formula_or_logic":"Direct questionnaire response; retain original code/state.","formula_provenance":"official 2025 questionnaire and codebook","raw_microdata_status":"Direct labelled variable available; not a constructed formula check.","final_input_status":status,"remaining_uncertainty":detail})
    csv("431_official_variable_definition_register.csv",register)

    questions=[
     ("internet_use","CON24","Have you used the Internet in the past seven days?","1 Yes; 2 No; 3 DK; 4 Refused","Total sample","CON25 follows when CON24=2,3,4."),
     ("internet_use","CON25","Did you use the Internet in the past three months?","1 Yes; 2 No; 8 DK; 9 Refused","CON24=2,3,4","The official questionnaire asks follow-up after non-Yes response; output construction is the already approved con24/con25 formula."),
     ("account","FIN1 / WP19548_R","Currently has an account at a bank, savings and credit cooperative, microfinance institution, or similar formal institution.","1 Yes; 2 No; 3 DK; 4 Refused","Total sample","Official account construction also uses account/payment receipt indicators; this is not a single-question field."),
     ("account","FIN2 / WP14888_R","Personally has a debit or ATM card connected to an account.","1 Yes; 2 No; 3 DK; 4 Refused","Total sample","Included in acc24fin source family."),
     ("account_mob","FIN12 / WP19480_R_F","Used a mobile phone to keep/save money, make payments, buy things, or send/receive money and personally used mobile money products.","1 Yes; 2 No; 3 DK; 4 Refused","Total sample with the source FIN12 filter applied","Other official mobile-account signals include government, wage, and agricultural payments received through mobile."),
     ("account_mob","FIN39B / WP19517_R; FIN34B / WP19509_R; FIN43B / WP19524","Government, wage, and agricultural payments through mobile phone.","Each item: 1 Yes; 2 No; 3 DK; 4 Refused","FIN39 if FIN37 or FIN38=1; FIN34 if FIN32=1; FIN43 if FIN42=1","These are marginal account-ownership signals in AD_2024.R."),
     ("anydigpayment","FIN3, FIN12, FIN25E_2, FIN26/27, FIN28/29, FIN30/31, FIN32/34, FIN37/38/39, FIN42/43","Made OR received digital payment; composite includes digital account/mobile, merchant, utility, remittance, wage, government, pension and agriculture payment components; Q5 short questionnaire uses imputation branch.","Original item codes preserved per questionnaire; component codes include yes/no/DK/refused.","Component-specific official routes apply; six economies used abbreviated questionnaire Q5.","Exact implemented formula is in Constructed_Variables.R and Time_Series_Variables.R; some component variables are unavailable in labelled CSV."),
     ("pay_utilities","FIN30 / WP14940","Personally made regular electricity, water, or trash payments in past 12 months.","1 Yes; 2 No; 3 DK; 4 Refused","Total sample","FIN31 multi-select items ask only if FIN30=1; FIN31C and FIN31D have further conditional routes."),
     ("pay_utilities","FIN31A-D / WP19504_R, WP19505, WP24009, WP24010","Bank account, mobile phone, cash to bank/agent, exclusive cash methods.","1 Yes; 2 No; 3 DK; 4 Refused","FIN31 only if FIN30=1; FIN31C and FIN31D as documented in questionnaire","Macro formulas also depend on i24/m24 availability."),
     ("receive_wages","FIN32 / WP19507_R","Received salary or wages from an employer in past 12 months.","1 Yes; 2 No; 3 DK; 4 Refused","Total sample","FIN34 only if FIN32=1; exact ts_wg_* recipes absent from public package."),
     ("receive_wages","FIN34A-D / WP19508_R, WP19509_R, WP21384_R, WP21385_R","Employer wage payments into account, through mobile phone, cash, or card.","1 Yes; 2 No; 3 DK; 4 Refused","FIN32=1; FIN34C/FIN34D have documented chained routes","Final output category formula known, but exact ts_wg macro logic remains unresolved."),
     ("receive_transfers","FIN37 / WP21386; FIN38 / WP19515","Government financial support and public-sector pension receipt.","1 Yes; 2 No; 3 DK; 4 Refused","Total sample","FIN39 is asked when FIN37 or FIN38=1; exact ts_gt_* macros absent from public package."),
     ("receive_transfers","FIN39A-D / WP19516_R, WP19517_R, WP21388_R, WP21389_R","Government or pension payments into account, mobile, cash, or card.","1 Yes; 2 No; 3 DK; 4 Refused","FIN37=1 or FIN38=1; FIN39C/D chained route","Final output category formula known, exact upstream macro rules unresolved."),
     ("domestic_remittances","FH1 / WP19494_R; FIN28 / WP21379_R; FH2 / WP24018; FIN29 / WP21381_R","Sent domestic remittance; digital send; received domestic remittance; digital receipt.","1 Yes; 2 No; 3 DK; 4 Refused","FIN28/FIN29 have source-specific filters; FIN29 follows receipt=yes. Country/module routing uses findex_q.","Official Constructed_Variables.R defines aggregate and digital aggregates."),
     ("saved","FIN17A/B/C/F; FIN18 / WP15165_R, WP21375_R, WP19486_R, WP21374_R, WP14914_R","Saved/set aside money through formal account, mobile money, informal group/person, old age, or any reason in past 12 months.","FIN17 items: 1 Yes; 2 No; 3 DK; 4 Refused; FIN18 codes per questionnaire.","FIN17B only when mobile money filter; FIN17D/E conditional; aggregate uses listed source items.","Official Time_Series_Variables.R says any positive item yields 1; otherwise eligible 2024 wave yields 0."),
    ]
    csv("432_upstream_question_catalogue.csv",[{"scoring_variable":v,"question_ids":qid,"question_or_indicator_wording":q,"response_codes":codes,"respondent_universe":universe,"routing_and_notes":route,"source_status":"Official questionnaire/code"} for v,qid,q,codes,universe,route in questions])

    formulas=[]
    for v,(indicator,upstream,formula,status,recon) in VARS.items():
        formulas.append({"variable":v,"official_indicator":indicator,"upstream_items":upstream,"authoritative_formula":formula,"provenance_file":("Time_Series_Variables.R + Constructed_Variables.R" if v in {"anydigpayment","domestic_remittances","saved"} else "AD_2024.R" if v in {"account","account_mob"} else "Global Findex Microdata Variable Naming Script R"),"provenance_type":"official code; not inferred from matching values","reproduction_status":"EMPIRICALLY_RECONCILED" if v in {"internet_use","account","saved"} else ("OFFICIAL_FORMULA_RECOVERED_RAW_INPUTS_INCOMPLETE" if status=="CONSTRUCTED_FORMULA_VERIFIED" else "BLOCKED_MISSING_OFFICIAL_MACROS")})
    csv("433_authoritative_construction_formulas.csv",formulas)

    routes=[
     {"variable":"account","eligibility":"i24/m24 module eligibility","routing":"acc24fin aggregates formal account/debit-card and marginal payments; acc24mob aggregates Fin12 filtered mobile use and mobile receipt of government/wages/agriculture; acc24any combines them with explicit eligibility/missing branches.","missing_policy":"NA unless source module eligibility supports a zero; DK/refused in source questions are not user-facing No.","source":"AD_2024.R"},
     {"variable":"account_mob","eligibility":"m24=1","routing":"Fin12 filtered mobile-money source plus mobile receipts for government, wage, and agriculture.","missing_policy":"NA when m24 not established; preserve question state.","source":"AD_2024.R"},
     {"variable":"anydigpayment","eligibility":"2024 sample, excluding or imputing Q5 abbreviated questionnaire as explicitly coded","routing":"Normal formula uses account ownership and components of digital send/receive, merchant and bill payment. Q5 sets 1 if the specified made-payment/fin3/merchant evidence is positive, else 0.","missing_policy":"Outside coverage NA; Q5 is an explicit source imputation, not an officer inference.","source":"Constructed_Variables.R; Time_Series_Variables.R"},
     {"variable":"pay_utilities","eligibility":"i24=1 or module source eligibility; FIN31 items gated by FIN30=1","routing":"Digital, cash-only, other, no utility bill, DK/refusal priority order as naming script.","missing_policy":"Unmatched/missing remains NA; don't equate not asked with code 4.","source":"Time_Series_Variables.R; naming script; questionnaire"},
     {"variable":"receive_wages","eligibility":"FIN32 total sample; FIN34 when FIN32=1","routing":"Final category uses ts_wg_* macros then FIN32 no/DK/ref. Macro definitions not located.","missing_policy":"Final else NA; do not resolve absent macros by guessing.","source":"Naming script; questionnaire"},
     {"variable":"receive_transfers","eligibility":"FIN37/FIN38 total sample; FIN39 if either yes","routing":"Final category uses ts_gt_* macros then FIN37 no/DK/ref. Macro definitions not located.","missing_policy":"Final else NA; do not resolve absent macros by guessing.","source":"Naming script; questionnaire"},
     {"variable":"domestic_remittances","eligibility":"Questionnaire identifier findex_q; some country/questionnaire versions are excluded","routing":"Aggregate send/receive and digital aggregates use FIN28/FH1/FIN29/FH2 outputs and module routing.","missing_policy":"Code 4 combines DK/refusal in named output; Q5/unasked case remains NA by source logic.","source":"Constructed_Variables.R; naming script"},
     {"variable":"saved","eligibility":"2024 survey wave; source questions/availability as documented","routing":"FIN17A/B/C/F or FIN18; FIN17B mobile account filter; additional FIN17D/E routes do not change aggregate inputs.","missing_policy":"No positive item becomes 0 under official wave rule; public labelled output missing is preserved as missing.","source":"Time_Series_Variables.R"},
     {"variable":"internet_use","eligibility":"CON24 total; CON25 conditional on CON24=2/3/4","routing":"Approved con24/con25 derivation unchanged.","missing_policy":"Do not treat DK/refused/unasked as No.","source":"Connectivity questionnaire; prior raw reconciliation"},
    ]
    csv("434_respondent_universe_and_routing.csv",routes)

    raw=pd.read_csv(RAW,low_memory=False)
    internet=pd.read_csv(W_REPORT/"424_source_reconciliation_results.csv")
    internet_row=internet[internet.variable=="internet_use"].iloc[0]
    a=raw.account_fin.eq(1)|raw.account_mob.eq(1)
    account_cmp=raw.account.notna()
    account_mis=int((raw.loc[account_cmp,"account"].astype(int)!=a.loc[account_cmp].astype(int)).sum())
    saved_inputs=["fin17a","fin17b","fin17c","fin17f","fin18"]
    saved=raw[saved_inputs].eq(1).any(axis=1).astype(int)
    saved_cmp=raw.saved.notna()
    saved_mis=int((saved.loc[saved_cmp].astype(int)!=raw.loc[saved_cmp,"saved"].astype(int)).sum())
    reconc=[
      {"variable":"internet_use","formula":"con24==1 OR con25==1 (prior approved baseline)","total_records":len(raw),"eligible_records":int(internet_row.n_comparable),"excluded_records":len(raw)-int(internet_row.n_comparable),"mismatches":int(internet_row.mismatches),"status":"PASS_REGRESSION_BASELINE","limitation":"Reused Stage 2O-W/X result; no formula change."},
      {"variable":"account","formula":"account_fin==1 OR account_mob==1 as output-layer check, now corroborated by official AD_2024.R acc24any logic","total_records":len(raw),"eligible_records":int(account_cmp.sum()),"excluded_records":int((~account_cmp).sum()),"mismatches":account_mis,"status":"PASS_OUTPUT_LAYER; SOURCE_FORMULA_DOCUMENTED","limitation":"The source microdata provides acc24fin/acc24mob outputs, not all raw WP fields and eligibility flags needed to independently rebuild these components."},
      {"variable":"saved","formula":"any of fin17a, fin17b, fin17c, fin17f, fin18 equals 1; compare only where labelled saved is observed","total_records":len(raw),"eligible_records":int(saved_cmp.sum()),"excluded_records":int((~saved_cmp).sum()),"mismatches":saved_mis,"status":"PASS_ON_OBSERVED_LABELLED_ROWS","limitation":"41136 target-missing rows excluded and remain missing; no zero assignment made for them."},
    ]
    for v in ["account_mob","anydigpayment","pay_utilities","receive_wages","receive_transfers","domestic_remittances"]:
        reconc.append({"variable":v,"formula":"See authoritative formula register","total_records":len(raw),"eligible_records":0,"excluded_records":len(raw),"mismatches":"NOT_EVALUABLE","status":"SOURCE_CODE_RECOVERED_BUT_RAW_FORMULA_RECONCILIATION_BLOCKED" if v not in {"receive_wages","receive_transfers"} else "NOT_EVALUABLE_MACRO_DEFINITIONS_MISSING","limitation":"Required underlying source fields/module identifiers are absent from the labelled CSV; matching final outputs is not treated as proof."})
    csv("435_raw_data_formula_reconciliation.csv",reconc)

    contract=[]
    for v,(status,detail) in DIRECT.items():
        contract.append({"input":v,"required_status":status,"field_status":"CONTEXT_ONLY" if v=="con1" else "VISIBLE_QUESTION_READY_WITH_SOURCE_ROUTE","bank_officer_action":"Record original response and state","blocker":detail if status!="CONTEXT_ONLY" else "Excluded from scoring"})
    for v,(indicator,upstream,formula,status,recon) in VARS.items():
        contract.append({"input":v,"required_status":status,"field_status":"BACKEND_DERIVED_READY" if status=="BACKEND_DERIVED_VERIFIED" else "BACKEND_DERIVED_FROM_VERIFIED_SOURCE_QUESTIONS" if status=="CONSTRUCTED_FORMULA_VERIFIED" else "BLOCKED","bank_officer_action":"Answer verified source questions; never calculate the constructed value" if status!="UNRESOLVED_SOURCE_DEFINITION" else "Do not field until macro definitions are recovered","blocker":recon})
    contract.append({"input":"response_state","required_status":"PRESERVE_DISTINCT_STATES","field_status":"REQUIRED","bank_officer_action":"Keep DK, Refused, Not applicable, Not asked, and missing separately","blocker":"No coercion of not asked/missing to No"})
    csv("436_final_assessment_input_contract.csv",contract)
    csv("437_remaining_source_blockers.csv",[
      {"variable":"receive_wages","blocker":"Official naming script uses ts_wg_dig, ts_wg_cashonly, ts_wg_any; their definitions are absent from downloaded public ZIP scripts.","needed":"Authoritative definitions for all three macros and their source inputs/eligibility; possibly restricted Gallup cleaning module or World Bank clarification."},
      {"variable":"receive_transfers","blocker":"Official naming script uses ts_gt_dig, ts_gt_cashonly, ts_gt_any; their definitions are absent from downloaded public ZIP scripts.","needed":"Authoritative definitions for all three macros and source/question routing; possibly restricted Gallup cleaning module or World Bank clarification."},
      {"variable":"empirical raw reconstructions","blocker":"The labelled CSV contains 199 final labelled columns, not all raw WP variables, i24/m24 flags, findex_q, or source macro columns.","needed":"A public variable-level construction dataset or authorized access to source module inputs and country/module routing."},
    ])

    schema=json.loads((ROOT/"data/financial_inclusion/reference/component02_customer_assessment_form_schema_v1.0.json").read_text(encoding="utf-8"))
    for section in schema["sections"]:
        for question in section["questions"]:
            if question.get("source_variable") == "con24":
                question["options"] = [
                    {"label": "Yes", "code": 1},
                    {"label": "No", "code": 2},
                    {"label": "Don't know", "code": 3},
                    {"label": "Refused", "code": 4},
                ]
                question["validation_rule"] = "Accept only source codes 1,2,3,4; preserve DK/refusal/not-asked/missing state."
            elif question.get("source_variable") == "con25":
                question["visibility_rule"] = "Display only when con24=2,3,4"
    schema["schema_version"]="2O-Y-v2.0"
    schema["supersedes"]="2O-W-v1.0"
    schema["status"]="NOT_FIELD_READY_TWO_SOURCE_MACRO_BLOCKERS"
    schema["source_recovery_note"]="Account and account_mob are account ownership indicators (not the Stage 2O-W prose description of mobile-money activity); account_mob means has a mobile money account. Formulas/routes are governed by Stage 2O-Y evidence. receive_wages and receive_transfers remain blocked because the named ts_* macro definitions are absent from the public package."
    schema["source"]["raw_labelled_csv_status"]="available respondent-level labelled microdata; 144090 rows and 199 columns; upstream construction inputs are incomplete"
    schema["source"]["raw_labelled_csv_rows"]=len(raw)
    schema["source"]["raw_labelled_csv_columns"]=raw.shape[1]
    schema["authoritative_constructed_input_contract"]={v:{"official_indicator":row[0],"upstream_source_items":row[1],"formula":row[2],"status":row[3],"reconciliation":row[4]} for v,row in VARS.items()}
    schema["version_history"]=[{"version":"2O-W-v1.0","status":"FORM_SPECIFICATION_CREATED_WITH_SOURCE_BLOCKERS"},{"version":"2O-Y-v2.0","status":"NOT_FIELD_READY_TWO_SOURCE_MACRO_BLOCKERS","change":"Corrected account_mob indicator meaning and added authoritative formula/source status; no scoring or model mapping changed."}]
    (ROOT/"data/financial_inclusion/reference/component02_customer_assessment_form_schema_v2.0.json").write_text(json.dumps(schema,indent=2,ensure_ascii=False),encoding="utf-8")

    z=zipfile.ZipFile(REF/"global_findex_2025_reproducibility.zip")
    expected=["Findex_Questionnaire.R","ID_Questionnaire.R","AD_2024.R","TS_Summary.R","Constructed_Variables.R","Time_Series_Variables.R","Connectivity_Questionnaire.R"]
    found={Path(n).name for n in z.namelist()}
    summary={"stage":"2O-Y","completion_decision":"SOURCE_RECOVERY_PARTIALLY_COMPLETE","assessment_contract":"NOT_FIELD_READY","downloaded_public_files":len(SOURCES),"reproducibility_zip_bytes":(REF/"global_findex_2025_reproducibility.zip").stat().st_size,"requested_repro_files_found":{n:n in found for n in expected},"constructed_formula_verified":["account","account_mob","anydigpayment","pay_utilities","domestic_remittances","saved"],"backend_derived_verified":["internet_use"],"unresolved_definitions":["receive_wages","receive_transfers"],"reconciliations":{"internet_use":{"n":len(raw),"mismatches":int(internet_row.mismatches)},"account":{"n":int(account_cmp.sum()),"mismatches":account_mis,"scope":"output layer; official formula also recovered"},"saved":{"n":int(saved_cmp.sum()),"excluded_missing":int((~saved_cmp).sum()),"mismatches":saved_mis}},"raw_inputs_lacking_for_full_reproduction":["account raw WP inputs and i24/m24", "anydigpayment component macros and findex_q", "account_mob component WP inputs and m24", "payment/remittance source macros and/or findex_q"],"schema_updated":True,"new_schema_version":"2O-Y-v2.0","field_ready":False,"scoring_or_models_changed":False,"restricted_access_note":"The World Bank README states raw Gallup inputs are proprietary/not included and the package cannot fully replicate the analysis. No restricted data was accessed.","recommended_next_stage":"Resolve receive_wages and receive_transfers macro definitions with World Bank source documentation or authorized Gallup cleaning code; then finalize source-question form design and re-run formula tests before any frontend implementation."}
    (OUT/"438_stage2oy_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (OUT/"439_stage2oy_methodology_and_source_report.md").write_text("""# Stage 2O-Y: Authoritative source recovery\n\n## Decision\n\n**SOURCE_RECOVERY_PARTIALLY_COMPLETE; NOT_FIELD_READY.** Official public R code resolves the formulas for account ownership, mobile money account ownership, any digital payment, utilities, domestic remittances, and savings. The final formulas for wage receipts and government transfers reference `ts_wg_*` and `ts_gt_*` macros whose definitions are absent from the downloaded public package. The existing scoring contract therefore cannot yet be translated safely into a complete officer-facing assessment.\n\n## Source acquisition and scope\n\nSix public artifacts were downloaded to `data/financial_inclusion/reference/world_bank_source_materials/`: 2025 Global Findex and connectivity questionnaires, indicator mapping workbook, official variable naming script, reproducibility ZIP, and README. SHA-256 hashes, byte counts, source URLs, and download date are in `430_world_bank_source_inventory.csv`. The specified F1 dictionary URL is an USA-economy dictionary page; it lists the standard 199-field schema but is not treated as a global construction source.\n\nThe ZIP includes `Findex_Questionnaire.R`, `ID_Questionnaire.R`, `AD_2024.R`, `TS_Summary.R`, plus `Constructed_Variables.R`, `Time_Series_Variables.R`, and `Connectivity_Questionnaire.R`. These relevant scripts and the package README were extracted under the same reference directory. The README says restricted/proprietary Gallup raw inputs are not included and full replication is not possible. The package code is inspected as authoritative code evidence; no restricted source was accessed.\n\n## Formula findings\n\n- `account` maps to `acc24any`. `AD_2024.R` documents eligibility-aware construction from `acc24fin` and `acc24mob`. The account output equals the OR check on the labelled account outputs for all 144,090 rows, with zero disagreements. This is output-layer reconciliation, not independent reconstruction of the underlying WP account components.\n- `account_mob` maps to `acc24mob`; the source code uses mobile-money eligibility and positive responses from FIN12 plus eligible mobile receipts of government transfers, wages, and agricultural payments. The earlier Stage 2O-W prose that described this as mobile money use for bills/sending/receiving is inaccurate; the indicator is mobile money account ownership.\n- `anydigpayment` maps to `ts_digpay_imputed`. Official code documents made-or-received payment construction and a Q5 abbreviated-questionnaire branch that uses made-digital-payment, account-use (FIN3), and digital merchant-payment evidence. The component fields and `findex_q` are not all present in the labelled CSV, so the formula is recovered from code but not independently reconciled for every record.\n- `pay_utilities` has official category priority: account/phone payment, cash only, other payment, no utility payment, DK/refusal, else missing. Its utility macro definitions and questionnaire routes are published.\n- `domestic_remittances` has official digital/any/no/DK-refusal category logic. Its send/receive and digital aggregate definitions are in `Constructed_Variables.R`; the source’s `findex_q` routing is retained. Full raw reconstruction is blocked by absent original WP variables and module identifiers.\n- `saved` is `ts_anysavings`, a positive response to any of FIN17A/B/C/F or FIN18 in the 2024 source path. Reconstructed from the corresponding labelled variables on 102,954 observed target rows: zero mismatches. The 41,136 target-missing rows were excluded and left missing.\n- `internet_use` is unchanged; Stage 2O-W/X baseline remains 144,090 rows and zero mismatches.\n- `receive_wages` and `receive_transfers` final category branches are printed in the naming script, but the referenced `ts_wg_*` and `ts_gt_*` definitions were not found among package scripts. Questionnaire question wording/routes alone do not establish the exact formulas. Both remain unresolved.\n\nDetailed definitions, upstream question catalogue, formulas, routing, and reconciliation counts are in outputs 431–435.\n\n## Assessment contract and schema\n\n`con1` remains `CONTEXT_ONLY`, outside Scenario A scoring. Direct questions can be captured with source codes and skip states. Verified constructed fields must be calculated by the backend from documented source questions; an officer must not manually enter their derived categories. `receive_wages` and `receive_transfers` remain blocked. Preserve DK, Refused, Not applicable, Not asked, and missing separately.\n\nA versioned [2O-Y-v2.0 schema](../../../../data/financial_inclusion/reference/component02_customer_assessment_form_schema_v2.0.json) supersedes Stage 2O-W v1.0 because official evidence corrects the `account_mob` indicator meaning and supplies construction status. No Scenario A mapping or model artifact changed.\n\n## Architecture and next stage\n\nNo React or FastAPI changes were made. Next, recover the missing wage and transfer macro definitions from an authoritative World Bank clarification or authorized Gallup cleaning-code access. Then validate the two remaining formulas and produce the final source-question form contract. Do not start frontend implementation until that contract is complete.\n""",encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
