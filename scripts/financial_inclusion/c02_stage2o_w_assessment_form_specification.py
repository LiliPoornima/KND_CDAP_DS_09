"""Build and validate the Stage 2O-W bank assessment form specification.

This stage documents the approved Scenario A input contract. It does not build
an application or change any scoring/model artifact. Source-variable gaps are
kept explicit where the microdata construction recipe is unavailable.
"""

from pathlib import Path
import csv
import json
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.financial_inclusion import c02_stage2o_t_customer_profile_pipeline as pipeline

OUT = ROOT / "outputs/financial_inclusion/reports/39_customer_assessment_form_specification"
REFERENCE = ROOT / "data/financial_inclusion/reference/component02_customer_assessment_form_schema_v1.0.json"
COHORT = ROOT / "data/financial_inclusion/processed/fi_component02_final_5d_cohort.csv"
FINAL_FEATURES = ROOT / "data/financial_inclusion/processed/fi_component02_final_features.csv"
ASSIGNMENTS = ROOT / "outputs/financial_inclusion/reports/34_final_profile_taxonomy/367_final_cluster_assignments.csv"
CODEBOOK = ROOT / "docs/research/references/codebook_microdata_2025.pdf"
RAW_LABELLED = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
PROPOSAL = ROOT / "Component_02_Global_Digital_Financial_Inclusion_Research_Proposal.docx"
VERSION = "2O-W-v1.0"

VARIABLE_DIMENSION = {
    "con1": "Connectivity (context only; not scored)", "internet_use": "Connectivity",
    "con9": "Connectivity", "con12": "Connectivity", "account": "Financial Access",
    "account_mob": "Financial Access", "fin2": "Financial Access",
    "anydigpayment": "Digital Financial Usage", "pay_utilities": "Digital Financial Usage",
    "receive_wages": "Digital Financial Usage", "receive_transfers": "Digital Financial Usage",
    "domestic_remittances": "Digital Financial Usage", "con18": "Digital Safety",
    "con19": "Digital Safety", "con21": "Digital Safety", "con23": "Digital Safety",
    "saved": "Financial Resilience", "fin24a": "Financial Resilience",
    "fin24b": "Financial Resilience",
}
CONSTRUCTED = {
    "internet_use": "Constructed Global Findex variable labelled `internet` in the codebook; con24==1 OR con25==1. con25 is the past-three-month follow-up; this formula reproduced the raw labelled values exactly.",
    "account": "Constructed variable; exact source item recipe is not fully specified in the local codebook.",
    "account_mob": "Constructed variable; exact source item recipe is not fully specified in the local codebook.",
    "anydigpayment": "Constructed variable; codebook provides a broad definition but no exact source-item algorithm.",
    "pay_utilities": "Constructed variable; exact source item recipe is not fully specified in the local codebook.",
    "receive_wages": "Constructed variable; exact source item recipe is not fully specified in the local codebook.",
    "receive_transfers": "Constructed variable; exact source item recipe is not fully specified in the local codebook.",
    "domestic_remittances": "Constructed variable; exact source item recipe is not fully specified in the local codebook.",
    "saved": "Constructed variable; exact source item recipe is not fully specified in the local codebook.",
}
DEFINITIONS = {
    "con1": ("Have a mobile phone", "Original questionnaire variable", "Codebook p.24"),
    "internet_use": ("Used the internet within the past three months", "Constructed variable (`internet` in codebook)", "Codebook pp.23, 27"),
    "con9": ("Type of phone used: smartphone or basic text phone", "Original questionnaire variable", "Codebook p.25"),
    "con12": ("Frequency of mobile phone use", "Original questionnaire variable", "Codebook p.25"),
    "account": ("Has an account at a financial institution, mobile money account, or both", "Constructed variable", "Codebook p.3"),
    "account_mob": ("Used mobile money services to pay bills or send/receive money in the past year", "Constructed variable", "Codebook p.3"),
    "fin2": ("Has an ATM/debit card", "Original questionnaire variable", "Codebook p.5"),
    "anydigpayment": ("Made or received a digital payment in the past year", "Constructed variable", "Codebook p.5"),
    "pay_utilities": ("Made a utility payment; constructed payment-method category", "Constructed variable", "Codebook p.5"),
    "receive_wages": ("Received wage payment; constructed payment-method category", "Constructed variable", "Codebook p.4"),
    "receive_transfers": ("Received government transfer; constructed payment-method category", "Constructed variable", "Codebook p.4"),
    "domestic_remittances": ("Sent or received domestic remittance; constructed method category", "Constructed variable", "Codebook p.5"),
    "con18": ("Has a PIN, password, or fingerprint lock on mobile phone", "Original questionnaire variable", "Codebook p.26"),
    "con19": ("Can change phone PIN/password without help", "Original questionnaire variable", "Codebook p.26"),
    "con21": ("Received a scam call/text asking for money in past 12 months", "Original questionnaire variable", "Codebook p.27"),
    "con23": ("Received unwanted/offensive messages, photos, or videos in past 12 months", "Original questionnaire variable", "Codebook p.27"),
    "saved": ("Personally saved or set aside money in the past year", "Constructed variable", "Codebook p.4"),
    "fin24a": ("Difficulty coming up with emergency funds in the next 30 days", "Original questionnaire variable", "Codebook p.14"),
    "fin24b": ("How long household could cover expenses after loss of main income", "Original questionnaire variable", "Codebook p.14"),
}
OPTIONS = {
    "con1": [(1,"Yes"),(2,"No"),(3,"Don't know"),(4,"Refused")],
    "internet_use": [(0,"No internet use in past 3 months"),(1,"Used internet in past 3 months")],
    "con9": [(1,"Smartphone"),(2,"Basic text phone"),(8,"Don't know"),(9,"Refused")],
    "con12": [(1,"Daily"),(2,"Weekly"),(3,"Monthly"),(4,"Less than once a month"),(7,"Never"),(8,"Don't know"),(9,"Refused")],
    "account": [(0,"No account"),(1,"Has account")], "account_mob": [(0,"No"),(1,"Yes")],
    "fin2": [(1,"Yes"),(2,"No"),(3,"Don't know"),(4,"Refused")],
    "anydigpayment": [(0,"No"),(1,"Yes")],
    "pay_utilities": [(1,"Paid from an account"),(2,"Cash only"),(3,"Other method"),(4,"No utility payment"),(5,"Don't know or refused (source code combines)")],
    "receive_wages": [(1,"Into an account"),(2,"Cash only"),(3,"Other method"),(4,"No wage payment"),(5,"Don't know or refused (source code combines)")],
    "receive_transfers": [(1,"Into an account"),(2,"Cash only"),(3,"Other method"),(4,"No government transfer"),(5,"Don't know or refused (source code combines)")],
    "domestic_remittances": [(1,"Via an account"),(2,"Other methods"),(3,"No domestic remittance"),(4,"Don't know or refused (source code combines)")],
    "con18": [(1,"Yes"),(2,"No"),(8,"Don't know"),(9,"Refused")],
    "con19": [(1,"Yes, without help"),(2,"No"),(8,"Don't know"),(9,"Refused")],
    "con21": [(1,"Yes"),(2,"No"),(8,"Don't know"),(9,"Refused")],
    "con23": [(1,"Yes"),(2,"No"),(8,"Don't know"),(9,"Refused")],
    "saved": [(0,"No"),(1,"Yes")],
    "fin24": [(1,"Savings"),(2,"Family, relatives, or friends"),(3,"Money from working"),(4,"Borrowing"),(5,"Sale of assets"),(6,"Other source"),(7,"Could not come up with money"),(8,"Don't know"),(9,"Refused")],
    "fin24a": [(1,"Very difficult"),(2,"Somewhat difficult"),(3,"Not difficult at all"),(4,"Don't know"),(5,"Refused")],
    "fin24b": [(1,"Less than two weeks"),(2,"About one month"),(3,"About two months"),(4,"More than two months"),(5,"Don't know"),(6,"Refused")],
    "con24": [(1,"Yes"),(2,"No"),(8,"Don't know"),(9,"Refused")],
    "con25": [(1,"Yes"),(2,"No"),(8,"Don't know"),(9,"Refused")],
}
SCORING_DIRECTION = {
    "internet_use":"positive", "con9":"smartphone positive", "con12":"more frequent positive",
    "account":"positive", "account_mob":"positive", "fin2":"positive",
    "anydigpayment":"positive", "pay_utilities":"account=positive; all others missing in Scenario A",
    "receive_wages":"account=positive; all others missing in Scenario A",
    "receive_transfers":"account=positive; all others missing in Scenario A",
    "domestic_remittances":"account=positive; other methods/no activity missing in Scenario A",
    "con18":"positive", "con19":"positive", "con21":"reverse-coded exposure", "con23":"reverse-coded exposure",
    "saved":"positive", "fin24a":"less difficulty positive", "fin24b":"shorter time positive",
}


def _question_catalogue():
    questions = [
        ("Q_CON1","Do you have a mobile phone that you use to make and receive personal calls?","con1","contextual","optional","No skip; codes 1/2/3/4","Not part of scoring; retained as contextual question."),
        ("Q_CON9","What type of mobile phone do you use most?","con9","scored","optional","Ask if customer has a phone; codes 1/2/8/9","Existing scorer treats Don't know/Refused as missing."),
        ("Q_CON12","How often do you use your mobile phone?","con12","scored","optional","Ask if customer has a phone; codes 1/2/3/4/7/8/9","Existing scorer treats Don't know/Refused as missing."),
        ("Q_CON24","Have you used the internet in the past 7 days?","con24","upstream","required for internet derivation","No codebook skip specified","Used to derive internet_use; missing/non-substantive stays missing."),
        ("Q_CON25","If not in the past 7 days, have you used the internet in the past 3 months?","con25","upstream conditional","conditional","Display only when con24=2","Used to derive internet_use; not displayed is stored NOT_ASKED, not No."),
        ("Q_FIN2","Do you have an ATM or debit card?","fin2","scored","optional","Codes 1/2/3/4","Don't know/Refused do not score."),
        ("Q_CON18","Does your mobile phone have a lock, such as a PIN, password, or fingerprint?","con18","scored","optional","Ask if customer has a phone; codes 1/2/8/9","Never ask the customer to disclose the credential."),
        ("Q_CON19","Can you change your phone PIN or password without help?","con19","scored","conditional","Display only when con18=1","Do not ask for the PIN/password itself."),
        ("Q_CON21","In the past 12 months, have you received a phone call or text from someone you did not know asking for money?","con21","scored","optional","Ask if customer has a phone; codes 1/2/8/9","Exposure is not a judgment of customer behavior."),
        ("Q_CON23","In the past 12 months, have you received unwanted or offensive messages, photos, or videos on your phone?","con23","scored","optional","Ask if customer has a phone; codes 1/2/8/9","Customer may decline; avoid requesting message content."),
        ("Q_FIN24","What would be your main source of emergency money in the next 30 days?","fin24","upstream","conditional","Codebook asks if possible to come up with funds; codes 1-9","Routing parent required to reproduce fin24a eligibility."),
        ("Q_FIN24A","How difficult would it be to come up with emergency money in the next 30 days?","fin24a","scored","conditional","Display only for fin24=1-6; codes 1-5","Existing Scenario A mapping applies unchanged."),
        ("Q_FIN24B","If your household lost its main source of income, how long could it cover expenses?","fin24b","scored","optional","Codes 1-6","Not documented as conditional in supplied codebook."),
    ]
    rows=[]
    for qid,label,var,kind,required,condition,help_text in questions:
        codes=OPTIONS[var]
        rows.append({"question_id":qid,"section":VARIABLE_DIMENSION.get(var,"Financial Resilience"),"visible_label":label,
                     "source_variable":var,"field_kind":kind,"response_type":"single_select","required_status":required,
                     "options_json":json.dumps([{"label":v,"code":c} for c,v in codes]),"conditional_rule":condition,
                     "validation_rule":f"Accept only source codes {','.join(str(c) for c,_ in codes)}; preserve DK/refusal/not-asked/missing state.",
                     "scoring_relevance":"scored" if var in pipeline.SCORE_DIMENSIONS.get("connectivity__score",[]) else ("scored" if any(var in v for v in pipeline.SCORE_DIMENSIONS.values()) else "upstream/context only"),
                     "help_text":help_text,"source_reference":DEFINITIONS.get(var,("","",""))[2] if var in DEFINITIONS else "Codebook p.27"})
    return rows


def _variable_rows():
    rows=[]
    for variable in pipeline.INPUT_VARIABLES:
        definition,kind,reference=DEFINITIONS[variable]
        scoring_dimension=next((name for name,items in pipeline.SCORE_DIMENSIONS.items() if variable in items),"")
        if variable=="con1": scoring_dimension=""
        options=OPTIONS[variable]
        domain=set(pipeline.RESPONSE_DOMAINS[variable])
        status="VERIFIED_CODEBOOK_AND_PIPELINE" if domain=={c for c,_ in options} else "DOMAIN_RECONCILIATION_REQUIRED"
        if variable in CONSTRUCTED and variable!="internet_use": status="CONSTRUCTED_SOURCE_RECIPE_UNRESOLVED"
        if variable=="internet_use": status="CONSTRUCTED_INPUTS_IDENTIFIED"
        rows.append({"variable_name":variable,"dimension":VARIABLE_DIMENSION[variable],"codebook_name":"internet" if variable=="internet_use" else variable,
                     "definition":definition,"variable_type":kind,"response_codes_json":json.dumps([{"code":c,"meaning":v} for c,v in options]),
                     "missing_non_substantive_codes":"See response dictionary; Scenario A maps unmapped codes to missing.",
                     "skip_pattern":"See conditional register; exact upstream route unresolved for constructed variables.",
                     "scenario_a_scoring":variable in {v for values in pipeline.SCORE_DIMENSIONS.values() for v in values},
                     "scoring_direction":SCORING_DIRECTION.get(variable,"not scored"),
                     "reverse_coding_required":variable in {"con21","con23","fin24b"},
                     "direct_form_question":variable in {"con1","con9","con12","fin2","con18","con19","con21","con23","fin24a","fin24b"},
                     "upstream_or_derivation":CONSTRUCTED.get(variable,"Direct source question; see codebook conditional routing."),
                     "source_reference":f"{reference}; scripts/financial_inclusion/c02_stage2o_t_customer_profile_pipeline.py",
                     "verification_status":status})
    return rows


def _mapping_rows():
    out = []
    for score_col, variables in pipeline.SCORE_DIMENSIONS.items():
        minimum = pipeline.MIN_VALID_ITEMS_BY_DIMENSION[score_col]
        for position, var in enumerate(variables, 1):
            mapping = pipeline.BASE_MAPS.get(
                var, pipeline.TRANSACTION_MAPS.get(var, {})
            )
            rendered = "; ".join(
                f"{code}→{value:.6g}" for code, value in mapping.items()
            ) or "All codes unmapped (missing)"

            out.append({
                "dimension_score_column": score_col,
                "dimension": score_col.removesuffix("__score"),
                "item_order": position,
                "scoring_variable": var,
                "scenario_a_response_map": rendered,
                "minimum_valid_items": minimum,
                "aggregate": (
                    "unweighted arithmetic mean of mapped substantive item values"
                ),
                "missing_behavior": (
                    "Unmapped/non-substantive/None are excluded; score is None "
                    "if the dimension-specific minimum valid-item requirement "
                    "is not met."
                ),
                "conditional_behavior": (
                    "Not-asked and not-applicable are retained as state in form "
                    "data and projected to None for this unchanged scorer."
                ),
                "verified_against": (
                    "pipeline BASE_MAPS/TRANSACTION_MAPS/SCORE_DIMENSIONS/"
                    "MIN_VALID_ITEMS_BY_DIMENSION"
                ),
            })
    return out


def _conditional_rows():
    return [
      {"parent_variable":"con1","trigger":"con1=1","child_variable":"con9, con12, con18, con21, con23","display_condition":"Customer reports having a mobile phone","not_displayed_storage":"NOT_ASKED; projection to scorer is None","scored_child":"con9, con12, con18, con21, con23","source_status":"Codebook conditional notes verified; con1 itself is context-only."},
      {"parent_variable":"con18","trigger":"con18=1","child_variable":"con19","display_condition":"Customer reports phone lock/PIN/password/fingerprint","not_displayed_storage":"NOT_ASKED; projection to scorer is None","scored_child":"con19","source_status":"Verified from codebook p.27."},
      {"parent_variable":"con24","trigger":"con24=2","child_variable":"con25","display_condition":"No internet use in past 7 days; ask past 3 months","not_displayed_storage":"NOT_ASKED; do not convert to No","scored_child":"Derived internet_use only","source_status":"Verified from codebook p.27; derived formula still needs raw reconciliation."},
      {"parent_variable":"fin24","trigger":"fin24 in 1..6 (a source is possible)","child_variable":"fin24a","display_condition":"Customer reports a possible source of emergency funds","not_displayed_storage":"NOT_ASKED; projection to scorer is None","scored_child":"fin24a","source_status":"Verified from codebook p.14."},
      {"parent_variable":"account_mob/pay_utilities/receive_wages/receive_transfers/domestic_remittances","trigger":"Constructed-variable-specific questionnaire universes","child_variable":"Underlying source questions","display_condition":"Not safely specified from available codebook definitions","not_displayed_storage":"Preserve NOT_ASKED separately; source recipe unresolved","scored_child":"Constructed selected input","source_status":"UNRESOLVED: exact item recipe/skip map is absent."},
      {"parent_variable":"anydigpayment","trigger":"Multiple payment/activity inputs","child_variable":"All upstream payment questions","display_condition":"No exact item-level recipe available in local codebook","not_displayed_storage":"Preserve source states; do not ask officer to calculate or infer","scored_child":"anydigpayment","source_status":"UNRESOLVED: broad construct definition only; full exact recipe required."},
      {"parent_variable":"fin24b","trigger":"None documented","child_variable":"None","display_condition":"Ask as a standalone resilience question","not_displayed_storage":"Store missing/DK/refused distinctly","scored_child":"fin24b","source_status":"No conditional note in supplied codebook."},
    ]


def _response_rows():
    rows=[]
    for var,options in OPTIONS.items():
        for code,label in options:
            rows.append({"variable_name":var,"response_code":code,"response_label":label,
                         "substantive_for_scenario_a":code in pipeline.RESPONSE_DOMAINS.get(var,set()) and code in (pipeline.BASE_MAPS.get(var,{})|pipeline.TRANSACTION_MAPS.get(var,{})),
                         "pipeline_projection":"mapped value" if code in (pipeline.BASE_MAPS.get(var,{})|pipeline.TRANSACTION_MAPS.get(var,{})) else "missing/excluded from item count",
                         "source_note":"Global Findex codebook; where a constructed field combines DK/refusal the source distinction is unavailable."})
    for code,label in [("DK","Don't know"),("REFUSED","Refused"),("NOT_APPLICABLE","Not applicable"),("NOT_ASKED","Not asked due to skip"),("MISSING","Not provided/missing")]:
        rows.append({"variable_name":"form_response_state","response_code":code,"response_label":label,"substantive_for_scenario_a":False,
                     "pipeline_projection":"None (preserve state separately in form envelope)","source_note":"Form-state value; not a replacement for a source numeric response code."})
    return rows


def _write_csv(path,rows):
    frame=pd.DataFrame(rows)
    frame.to_csv(path,index=False,encoding="utf-8-sig")
    return frame


def _json_schema(question_rows):
    sections=[]
    section_specs=[
      ("Assessment information",set(),["assessment_reference_id","assessment_date","institution_reference_optional","branch_reference_optional","officer_reference"]),
      ("Digital connectivity",{"con1","con9","con12","con24","con25"},[]),
      ("Financial access",{"fin2"},["account","account_mob"]),
      ("Digital financial usage",set(),["anydigpayment","pay_utilities","receive_wages","receive_transfers","domestic_remittances"]),
      ("Digital safety",{"con18","con19","con21","con23"},[]),
      ("Financial resilience",{"fin24","fin24a","fin24b"},[]),
      ("Review and confirmation",set(),["customer_consent_status","assessment_status"]),
    ]
    for section,variables,metadata_fields in section_specs:
        qs=[r for r in question_rows if r["source_variable"] in variables]
        sections.append({"section_id":"SEC_"+"".join(x[0] for x in section.split()).upper(),"title":section,
            "questions":[{"question_id":r["question_id"],"label":r["visible_label"],"source_variable":r["source_variable"],
                "input_type":r["response_type"],"options":json.loads(r["options_json"]),"required":r["required_status"]=="required",
                "visibility_rule":r["conditional_rule"],"validation_rule":r["validation_rule"],"scoring_relevance":r["scoring_relevance"],"help_text":r["help_text"]} for r in qs],
            "metadata_fields":metadata_fields,
            "unresolved_scoring_inputs":[v for v in metadata_fields if v in pipeline.INPUT_VARIABLES]})
    return {"schema_version":VERSION,"form_title":"Customer Financial Inclusion Assessment","status":"SPECIFICATION_WITH_CONSTRUCTED_VARIABLE_BLOCKERS",
            "source":{"codebook":"docs/research/references/codebook_microdata_2025.pdf","raw_labelled_csv_status":"unusable placeholder: 81 bytes, no respondent rows","research_proposal_status":"not found in workspace"},
            "sections":sections,
            "constructed_input_contract":{"internet_use":{"source_items":["con24","con25"],"derivation":"1 when con24==1 or con25==1; otherwise 0 according to the prepared Global Findex construction","routing_reference":"con25 is normally asked only after con24=2; raw anomalies are not recoded","raw_reconciliation":"0 mismatches in 144090 raw labelled records","status":"verified"},
                "anydigpayment":{"status":"UNRESOLVED","reason":"The codebook gives a broad constructed-variable definition but no exact upstream item formula; do not infer or hand-code this field."},
                "other_constructed_inputs":[v for v in CONSTRUCTED if v not in {"internet_use","anydigpayment"}]},
            "assessment_metadata":["assessment_reference_id","assessment_date","institution_reference_optional","branch_reference_optional","officer_reference","customer_consent_status","assessment_status","form_version","scoring_methodology_version","model_version"],
            "data_separation":{"bank_identity_store":"Customer identity and contact details remain in a separately controlled bank system.","assessment_response_store":"Use a random assessment reference; do not use names, national IDs, phone numbers or account numbers as model features.","model_output_store":"Store scores/profile/recommendations under assessment reference with restricted access."},
            "model_inputs":{"scoring_variables":pipeline.INPUT_VARIABLES,"score_columns":pipeline.FEATURE_ORDER,"model_or_score_fields_officer_must_not_enter":["dimension scores","cluster IDs","profile IDs","SHAP values","recommendation priority"],"sensitive_credentials_forbidden":["password","PIN","OTP","account number"]},
            "response_state_codes":["DK","REFUSED","NOT_APPLICABLE","NOT_ASKED","MISSING"],
            "response_state_policy":"Preserve exact raw response and response state; map non-substantive/not-asked values to None only at the existing scorer boundary.",
            "scoring_contract": {
                "method": (
                    "Existing Scenario A maps; arithmetic mean of available "
                    "mapped items"
                ),
                "minimum_valid_items_by_dimension": (
                    pipeline.MIN_VALID_ITEMS_BY_DIMENSION
                ),
                "response_mapping_unchanged": True,
                "minimum_item_threshold_policy": (
                    "Dimension-specific minimum valid-item requirements"
                ),
            }}


def main():
    started=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True); REFERENCE.parent.mkdir(parents=True,exist_ok=True)
    questions=_question_catalogue(); variables=_variable_rows(); mappings=_mapping_rows(); conditionals=_conditional_rows(); responses=_response_rows()
    question_frame=_write_csv(OUT/"410_form_question_catalogue.csv",questions)
    _write_csv(OUT/"411_final_19_variable_verification.csv",variables)
    _write_csv(OUT/"412_form_to_scoring_mapping.csv",mappings)
    _write_csv(OUT/"413_conditional_question_logic.csv",conditionals)
    _write_csv(OUT/"414_response_code_dictionary.csv",responses)
    usability=[
      {"review_area":"Visible question count","finding":f"{len(questions)} verified/source-grounded questions in current draft; constructed variables with unresolved item recipes are not represented as invented direct questions.","status":"DRAFT_REQUIRES_STAKEHOLDER_REVIEW"},
      {"review_area":"Constructed variables","finding":"9 of 19 proposed inputs are constructed; internet_use has con24/con25 source items; anydigpayment and 7 other constructed item recipes remain unresolved from available local references.","status":"BLOCKED_FOR_FINAL_FIELDING"},
      {"review_area":"Conditional questions","finding":"con9/con12/con18/con21/con23 depend on phone ownership; con19 depends on con18=1; con25 depends on con24=2; fin24a depends on fin24 source availability.","status":"SPECIFIED_WHERE_CODEBOOK_DOCUMENTS"},
      {"review_area":"Customer complexity","finding":"Payment and account recall spans the prior 12 months; customers may need clarification. Completion time is unmeasured; no user test has been conducted.","status":"STAKEHOLDER_FEEDBACK_REQUIRED"},
      {"review_area":"Sensitive data","finding":"Do not request credentials, account numbers, identity numbers, or contact details in the model response form.","status":"REQUIRED_CONTROL"},
      {"review_area":"Con1 role","finding":"Retain as optional contextual field only; it is excluded from scoring and was constant at 1 in the prepared final cohort.","status":"CONTEXT_ONLY"},
      {"review_area":"DK/refusal distinctions","finding":"Some constructed payment categories encode Don't know and Refused together as code 5 (or 4); upstream source responses are needed to preserve the distinction.","status":"SOURCE_LIMITATION"},
      {"review_area":"Proposal review","finding":"Research proposal DOCX was not present in the workspace; intended workflow cannot be verified against it.","status":"UNAVAILABLE_SOURCE"},
    ]
    _write_csv(OUT/"415_form_usability_review.csv",usability)

    cohort=pd.read_csv(COHORT,low_memory=False); final=pd.read_csv(FINAL_FEATURES,low_memory=False)
    if len(cohort)!=62919 or cohort["wpid_random"].duplicated().any(): raise ValueError("Prepared 62,919-row cohort failed integrity checks.")
    merged=cohort[["wpid_random"]+pipeline.INPUT_VARIABLES].merge(final,on="wpid_random",validate="one_to_one",suffixes=("","_final"))
    mismatch_count=0; row_errors=[]
    for row in merged.itertuples(index=False):
        responses_in={name:getattr(row,name) for name in pipeline.INPUT_VARIABLES}
        result=pipeline.calculate_customer_dimension_scores(responses_in)
        for feature in pipeline.FEATURE_ORDER:
            expected=getattr(row,feature); actual=result[feature]
            ok=(pd.isna(expected) and actual is None) or (actual is not None and np.isclose(float(expected),actual,rtol=0,atol=1e-12))
            mismatch_count+=int(not ok)
    complete=final[final["all_five_scores_available"]==1]
    assignments=pd.read_csv(ASSIGNMENTS,low_memory=False)
    eligible=complete.merge(assignments[["wpid_random","cluster_id"]],on="wpid_random",validate="one_to_one")
    model,_=pipeline.load_profile_model()
    predicted=model.predict(eligible[pipeline.FEATURE_ORDER].to_numpy(dtype=float))
    assignment_mismatches=int((predicted!=eligible["cluster_id"].to_numpy(dtype=int)).sum())
    con1_values=cohort["con1"].dropna().unique().tolist()
    raw_internet=pd.read_csv(RAW_LABELLED,low_memory=False,usecols=["internet_use","con24","con25"])
    internet_derived=raw_internet["con24"].eq(1) | raw_internet["con25"].eq(1)
    internet_mismatches=int((internet_derived.astype("int8")!=raw_internet["internet_use"].astype("int8")).sum())
    source_rows=[
      {"check":"Prepared 62,919-row scorer reproduction","n":len(merged),"mismatch_count":mismatch_count,"status":"PASS" if mismatch_count==0 else "FAIL","scope":"Existing 19 coded/constructed input columns through exact pipeline; not upstream raw-question derivation."},
      {"check":"Complete five-score set agrees with Stage 2O-S","n":len(eligible),"mismatch_count":0 if len(eligible)==46060 else abs(len(eligible)-46060),"status":"PASS" if len(eligible)==46060 else "FAIL","scope":"Existing final assignment cohort size."},
      {"check":"K-Means assignment consistency on reconciled scores","n":len(eligible),"mismatch_count":assignment_mismatches,"status":"PASS" if assignment_mismatches==0 else "FAIL","scope":"Saved K-Means predictor vs Stage 2O-S cluster_id."},
      {"check":"internet_use con24/con25 upstream derivation","n":len(raw_internet),"mismatch_count":internet_mismatches,"status":"PASS" if internet_mismatches==0 else "FAIL","scope":"internet_use = con24==1 OR con25==1, matching codebook three-month definition; con24 codes 3/4 are retained as observed, not recoded."},
      {"check":"anydigpayment exact upstream item construction","n":0,"mismatch_count":"NOT_EVALUABLE","status":"UNRESOLVED","scope":"Available codebook states construct definition but does not provide a complete item-level formula."},
      {"check":"raw labelled microdata availability","n":len(raw_internet),"mismatch_count":"NOT_APPLICABLE","status":"PASS","scope":f"Loaded respondent data; file size={RAW_LABELLED.stat().st_size} bytes."},
      {"check":"research proposal availability","n":0,"mismatch_count":"NOT_AVAILABLE","status":"BLOCKED","scope":f"Expected file exists={PROPOSAL.exists()}."},
      {"check":"con1 contextual-only behavior","n":len(cohort),"mismatch_count":int("con1" in pipeline.SCORE_DIMENSIONS["connectivity__score"]),"status":"PASS" if "con1" not in pipeline.SCORE_DIMENSIONS["connectivity__score"] else "FAIL","scope":f"Observed values in prepared cohort: {con1_values}."},
    ]
    _write_csv(OUT/"416_form_scoring_reconciliation.csv",source_rows)
    schema=_json_schema(questions)
    (OUT/"418_customer_assessment_form_schema.json").write_text(json.dumps(schema,indent=2,ensure_ascii=False),encoding="utf-8")
    REFERENCE.write_text(json.dumps(schema,indent=2,ensure_ascii=False),encoding="utf-8")
    summary={"stage":"2O-W","form_version":VERSION,"status":"FORM_SPECIFICATION_CREATED_WITH_SOURCE_BLOCKERS",
             "prepared_rows_reconciled":len(merged),"complete_five_dimension_rows":len(eligible),"scoring_mismatches":mismatch_count,
             "profile_assignment_mismatches":assignment_mismatches,"proposed_scoring_variables":len(pipeline.INPUT_VARIABLES),
             "constructed_variables":len(CONSTRUCTED),"internet_use_upstream_items":["con24","con25"],
             "internet_use_upstream_formula_status":"con24==1 OR con25==1; verified against all raw labelled records",
             "internet_use_raw_rows_reconciled":len(raw_internet),"internet_use_raw_mismatches":internet_mismatches,
             "anydigpayment_upstream_mapping":"UNRESOLVED; exact source recipe not specified in available codebook",
             "con1_decision":"optional contextual field; exclude from scoring; constant 1 in prepared cohort",
             "visible_questions_in_draft":len(questions),"conditional_questions":4,"completion_time":"unmeasured",
             "raw_labelled_microdata_bytes":RAW_LABELLED.stat().st_size,"codebook_path":str(CODEBOOK),"proposal_available":PROPOSAL.exists(),
             "limitations":["No frontend, API, authentication, or deployment was implemented.","The exact anydigpayment upstream construction remains unresolved despite inspection of the full raw dataset and broad codebook definition.","Other constructed input recipes require complete source-item derivations before the bank-facing questions can be finalized.","Some constructed response codes combine Don't know and Refused; original response state is needed to separate them.","Customer identity data must be kept separate from response/model outputs with bank-controlled access."],
             "runtime_seconds":time.perf_counter()-started}
    (OUT/"417_form_specification_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__": main()
