"""Stage 2O-AB model validation contract tests."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
SCRIPT=ROOT/"scripts/financial_inclusion/c02_stage2o_ab_model_operational_validation.py"
SPEC=importlib.util.spec_from_file_location("stage2o_ab",SCRIPT)
ab=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(ab)
OUT=ROOT/"outputs/financial_inclusion/reports/44_independent_model_operational_validation"
AA=ROOT/"models/financial_inclusion/fin11c_documentation_barrier_predictor_stage2oaa.joblib"
CAL=ROOT/"models/financial_inclusion/fin11c_calibration_candidates_stage2oab_research_only.joblib"
T=ROOT/"models/financial_inclusion/component02_kmeans_profile_supervised_classifier_stage2ot.joblib"
KM=ROOT/"models/financial_inclusion/component02_kmeans_k5_stage2os.joblib"
SCORER=ROOT/"scripts/financial_inclusion/c02_stage2o_t_customer_profile_pipeline.py"

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def test_reproduction_cohort_features_and_oof_are_exact():
    r=json.loads((OUT/"460_reproduction_results.json").read_text(encoding="utf-8"))
    assert r["cohort_n"]==21752 and r["positive_n"]==5090 and r["negative_n"]==16662
    assert r["target"]=="fin11c" and r["seed"]==42 and r["stratified_folds"]==5
    assert r["oof_probabilities_reproduced_max_abs_difference"]<=1e-12
    assert r["feature_columns_exact_order"]==["age","female","educ","inc_q","emp_in","urbanicity","internet_use","con9","con12","con18","con19","con21","con23","saved","fin24a","fin24b"]

def test_target_cohort_and_no_leakage_contract():
    _,mask,x,y=ab.prepare()
    assert len(y)==21752 and set(y.unique())=={0,1}
    assert not set(ab.aa.TARGET_SIBLINGS)&set(x.columns)
    assert not {"account_fin","account","account_mob","fin2","wpid_random","economy"}&set(x.columns)
    audit=json.loads((OUT/"460_reproduction_results.json").read_text(encoding="utf-8"))
    assert audit["artifact_integrity"]["hash_matches"] is True

def test_calibration_uses_training_only_and_reports_all_methods():
    c=json.loads((OUT/"462_calibration_metrics.json").read_text(encoding="utf-8"))
    assert "outer test outcomes are not used" in c["fit_protocol"]
    assert len(c["calibration_fit_audit"])==10
    assert all(not row["fit_used_outer_test_labels"] for row in c["calibration_fit_audit"])
    assert {r["model"] for r in c["aggregate"]}=={"uncalibrated","sigmoid","isotonic"}
    curves=pd.read_csv(OUT/"461b_calibration_curve_bins.csv")
    assert curves.groupby("model").size().eq(10).all()

def test_threshold_metrics_and_no_selected_threshold():
    m=ab.metrics(np.array([0,0,1,1]),np.array([.1,.6,.4,.9]),.5)
    assert m["true_negative"]==1 and m["false_positive"]==1 and m["false_negative"]==1 and m["true_positive"]==1
    assert m["specificity"]==.5 and m["recall"]==.5
    d=pd.read_csv(OUT/"463_threshold_analysis.csv")
    assert set(d.model)=={"uncalibrated","sigmoid","isotonic"}
    assert d.threshold.nunique()>20
    assert "selected_threshold" not in d.columns

def test_subgroup_minimum_support_and_shap_additivity():
    groups=pd.read_csv(OUT/"464_subgroup_performance.csv")
    small=groups[~groups.included_for_metrics]
    assert len(small)>0
    assert small.macro_f1.isna().all()
    shap=json.loads((OUT/"462_calibration_metrics.json").read_text(encoding="utf-8"))["shap_audit"]
    assert shap["additivity_passed"] and shap["additivity_max_abs_error"]<=.05
    assert shap["deterministic_sample_n"]==256
    assert (OUT/"466_shap_stability_analysis.csv").exists()

def test_artifact_integrity_and_protected_models_unchanged():
    assert sha(AA)=="6c3660a5b458c1e006e26b2dd33296b462b366c48f66c91a521802e89583e4a8"
    assert sha(T)=="601d346298dc9a8f6bc5adba06952966c3048ad92931d67a055f6a8dad5cc07e"
    assert sha(KM)=="6650ca30f84eeed564b4c17f3ea4c035d71932fd2a740b2aff9949f0c3ed36fc"
    bundle=__import__("joblib").load(CAL)
    assert bundle["status"]=="RESEARCH_ONLY_NOT_APPROVED_FOR_INFERENCE"
    assert bundle["operational_probability_use"] is False
    decision=json.loads((OUT/"468_integration_readiness_decision.json").read_text(encoding="utf-8"))
    assert decision["completion_decision"]=="RESEARCH_ONLY"
    meta=json.loads((ROOT/"models/financial_inclusion/component02_kmeans_k5_stage2os_metadata.json").read_text(encoding="utf-8"))
    assert meta["feature_columns"]==["connectivity__score","financial_access__score","digital_financial_usage__score","digital_safety__score","financial_resilience__score"]
    assert SCORER.exists()

