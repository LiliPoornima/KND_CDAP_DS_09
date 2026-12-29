import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
SCRIPT=ROOT/"scripts/financial_inclusion/c02_stage2o_z_final_upstream_source_recovery.py"
spec=importlib.util.spec_from_file_location("stage2oz",SCRIPT)
stage2oz=importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage2oz)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def test_macro_search_covers_official_package_and_confirms_only_use_site_hits():
    stage2oz.main()
    out=ROOT/"outputs/financial_inclusion/reports/42_final_upstream_source_recovery"
    search=pd.read_csv(out/"440_missing_macro_search_register.csv")
    assert set(search.search_term)==set(stage2oz.MACROS+ ["receive_wages","receive_transfers"])
    assert search.zip_text_files_scanned.eq(157).all()
    assert "figure_3_3_11.R" in search.loc[search.search_term=="ts_wg_dig","exact_zip_hits"].iloc[0]
    for macro in ["ts_wg_cashonly","ts_gt_dig","ts_gt_cashonly","ts_gt_any"]:
        assert pd.isna(search.loc[search.search_term==macro,"exact_zip_hits"].iloc[0])
    assert not search.loc[search.search_term.isin(stage2oz.MACROS),"macro_definition_found"].astype(bool).any()

def test_missing_macros_remain_blocked_and_no_formula_is_substituted():
    stage2oz.main()
    out=ROOT/"outputs/financial_inclusion/reports/42_final_upstream_source_recovery"
    ready=pd.read_csv(out/"445_final_19_variable_readiness_register.csv")
    assert len(ready)==19
    for name in ["receive_wages","receive_transfers"]:
        row=ready[ready.variable==name].iloc[0]
        assert row.final_status=="UNRESOLVED_SOURCE_DEFINITION"
        assert row.assessment_field_status=="BLOCKED"
        assert "absent" in row.empirical_evidence.lower()
    strategies=pd.read_csv(out/"444_alternative_form_input_strategies.csv")
    assert strategies.loc[strategies.strategy.str.startswith("C"),"decision"].iloc[0]=="RECOMMENDED"
    report=(out/"448_final_source_recovery_report.md").read_text(encoding="utf-8")
    assert "No formula or proxy has been invented" in report

def test_questionnaire_recovery_is_official_and_does_not_claim_formula_recovery():
    q=pd.read_csv(ROOT/"outputs/financial_inclusion/reports/42_final_upstream_source_recovery/443_official_questionnaire_recovery.csv")
    assert set(q.variable)=={"receive_wages","receive_transfers"}
    assert q.official_formula_recovered.eq("No: final categories are exposed by naming script, ts_wg_* macro definitions are missing." ).any()
    assert q.loc[q.variable=="receive_transfers","official_formula_recovered"].str.contains("ts_gt_\\*",regex=True).any()
    assert q.loc[q.variable=="receive_wages","universe_and_routing"].str.contains("FIN32=1").any()
    assert q.loc[q.variable=="receive_transfers","universe_and_routing"].str.contains("FIN37 or FIN38=1").any()
    assert q.question_ids.isna().all() if "question_ids" in q else True

def test_access_requirements_do_not_claim_application_or_access():
    access=pd.read_csv(ROOT/"outputs/financial_inclusion/reports/42_final_upstream_source_recovery/442_restricted_input_requirements.csv")
    assert access.official_access_procedure.str.contains("No procedure documented").any()
    assert access.loc[access.item.str.contains("Gallup raw"),"publicly_downloadable"].str.contains("No").any()
    summary=json.loads((ROOT/"outputs/financial_inclusion/reports/42_final_upstream_source_recovery/447_stage2oz_summary.json").read_text(encoding="utf-8"))
    assert summary["restricted_data"]["application_status"]=="NOT_APPLICABLE_NOT_SUBMITTED"
    assert summary["restricted_data"]["documented_access_procedure"] is False

def test_final_contract_preserves_context_state_and_correct_account_mob_meaning():
    ready=pd.read_csv(ROOT/"outputs/financial_inclusion/reports/42_final_upstream_source_recovery/445_final_19_variable_readiness_register.csv")
    assert ready.loc[ready.variable=="account_mob","official_indicator_meaning"].iloc[0]=="Has a mobile money account."
    assert ready.loc[ready.variable=="con1","final_status"].iloc[0]=="CONTEXT_ONLY"
    assert ready.loc[ready.variable=="con1","assessment_field_status"].iloc[0]=="CONTEXT_ONLY_EXCLUDED_FROM_SCORING"
    report=(ROOT/"outputs/financial_inclusion/reports/42_final_upstream_source_recovery/448_final_source_recovery_report.md").read_text(encoding="utf-8")
    assert all(x in report for x in ["Don't know", "Refused", "Not applicable", "Not asked", "Missing"])
    assert "do not convert missing or not-asked to No" in report

def test_verified_formulas_and_internet_baseline_preserved():
    ready=pd.read_csv(ROOT/"outputs/financial_inclusion/reports/42_final_upstream_source_recovery/445_final_19_variable_readiness_register.csv")
    y=pd.read_csv(ROOT/"outputs/financial_inclusion/reports/41_authoritative_source_recovery/431_official_variable_definition_register.csv")
    for name in ["account","account_mob","anydigpayment","pay_utilities","domestic_remittances","saved"]:
        assert ready.loc[ready.variable==name,"final_status"].iloc[0]==y.loc[y.variable==name,"final_input_status"].iloc[0]
    x=pd.read_csv(ROOT/"outputs/financial_inclusion/reports/40_constructed_variable_source_verification/424_source_reconciliation_results.csv")
    baseline=x[x.variable=="internet_use"].iloc[0]
    assert int(baseline.n_raw)==144090 and int(baseline.mismatches)==0

def test_existing_scenario_a_kmeans_and_schema_v2_are_unchanged():
    from scripts.financial_inclusion import c02_stage2o_t_customer_profile_pipeline as pipeline
    schema_hash=sha(stage2oz.SCHEMA)
    model_hash=sha(pipeline.MODEL_PATH)
    scoring_hash=sha(ROOT/"scripts/financial_inclusion/c02_stage2o_t_customer_profile_pipeline.py")
    assert len(pipeline.INPUT_VARIABLES)==19
    assert "con1" not in pipeline.SCORE_DIMENSIONS["connectivity__score"]
    assert pipeline.BASE_MAPS["internet_use"]=={0:0.0,1:1.0}
    row={v:None for v in pipeline.INPUT_VARIABLES}
    row.update({"internet_use":1,"con9":1,"con12":1,"account":1,"account_mob":1,"fin2":1,"anydigpayment":1,"pay_utilities":1,"receive_wages":1,"receive_transfers":1,"domestic_remittances":1,"con18":1,"con19":1,"con21":2,"con23":2,"saved":1,"fin24a":3,"fin24b":4})
    scores=pipeline.calculate_customer_dimension_scores(row)
    model,_=pipeline.load_profile_model()
    assert len(model.predict([[scores[c] for c in pipeline.FEATURE_ORDER]]))==1
    stage2oz.main()
    assert sha(stage2oz.SCHEMA)==schema_hash
    assert sha(pipeline.MODEL_PATH)==model_hash
    assert sha(ROOT/"scripts/financial_inclusion/c02_stage2o_t_customer_profile_pipeline.py")==scoring_hash

def test_architecture_direction_confirmed_without_implementation():
    summary=json.loads((ROOT/"outputs/financial_inclusion/reports/42_final_upstream_source_recovery/447_stage2oz_summary.json").read_text(encoding="utf-8"))
    assert summary["architecture"]=={"continue_fastapi":True,"continue_react":True,"streamlit":False,"component02_step":2,"dedicated_sidebar_navigation":True,"results_associated_with_selected_assessment_record":True}

