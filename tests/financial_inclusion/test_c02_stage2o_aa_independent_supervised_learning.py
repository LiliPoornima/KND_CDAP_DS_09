"""Contract tests for the independent Stage 2O-AA outcome model."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/financial_inclusion/c02_stage2o_aa_independent_supervised_learning.py"
SPEC = importlib.util.spec_from_file_location("stage2o_aa", SCRIPT)
aa = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(aa)

RAW = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
REPORT = ROOT / "outputs/financial_inclusion/reports/43_independent_supervised_learning"
KMEANS = ROOT / "models/financial_inclusion/component02_kmeans_k5_stage2os.joblib"
OLD_SUPERVISED = ROOT / "models/financial_inclusion/component02_kmeans_profile_supervised_classifier_stage2ot.joblib"
SCORER = ROOT / "scripts/financial_inclusion/c02_stage2o_t_customer_profile_pipeline.py"

def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def test_target_definition_and_official_provenance_are_recorded():
    spec = pd.read_csv(REPORT / "454_selected_target_specification.csv").iloc[0]
    audit = pd.read_csv(REPORT / "451_target_variable_definition_audit.csv")
    assert spec.target == "fin11c"
    assert "documentation" in spec.target_name
    assert "microdata.worldbank.org/catalog/7860/variable/F1/V43?name=fin11c" in spec.source
    row = audit[audit.variable == "fin11c"].iloc[0]
    assert "no bank/FI account" in row.respondent_universe
    assert row.target_type == "binary"

def test_target_predictors_and_leakage_register_are_separated():
    assert aa.TARGET not in aa.FEATURES
    assert not set(aa.FEATURES) & set(aa.TARGET_SIBLINGS)
    assert not set(aa.FEATURES) & {"account_fin", "account", "account_mob", "fin2", "wpid_random", "economy"}
    reg = pd.read_csv(REPORT / "455_predictor_feature_register.csv")
    excluded = set(reg.loc[~reg.included.astype(bool), "feature"])
    assert set(aa.TARGET_SIBLINGS) <= excluded
    assert {"receive_wages", "receive_transfers"} <= excluded
    leak = pd.read_csv(REPORT / "452_target_leakage_register.csv")
    assert leak.loc[leak.candidate_target == "fin11c", "label_embedding_status"].str.contains("not a K-Means input").all()

def test_correct_fin11c_universe_and_response_code_handling():
    data = pd.read_csv(RAW, low_memory=False)
    substantive = data.fin11c.isin([1, 2])
    assert (data.loc[substantive, "account_fin"] == 0).all()
    assert (data.loc[substantive, "fin2"] != 1).all()
    assert data.fin11c.loc[substantive].isin([1, 2]).all()
    encoded = aa._encode_candidate(pd.Series([1, 2, 3, 4, np.nan]), "fin11c")
    assert encoded.iloc[:2].tolist() == [1, 0]
    assert encoded.iloc[2:].isna().all()

def test_fold_preprocessing_is_in_model_pipeline_and_cv_is_reproducible():
    pipe = aa._pipeline(aa.build_models()["LogisticRegression"])
    assert list(pipe.named_steps) == ["preprocess", "model"]
    pre = pipe.named_steps["preprocess"]
    assert set(pre.transformers[0][1].named_steps) == {"imputer", "scale"}
    assert set(pre.transformers[1][1].named_steps) == {"imputer", "onehot"}
    labels = np.array([0] * 60 + [1] * 40)
    split_a = list(StratifiedKFold(5, shuffle=True, random_state=aa.SEED).split(np.zeros((100, 1)), labels))
    split_b = list(StratifiedKFold(5, shuffle=True, random_state=aa.SEED).split(np.zeros((100, 1)), labels))
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(split_a, split_b))

def test_metric_calculation_reports_discrimination_and_calibration():
    y = np.array([0, 0, 1, 1])
    p = np.array([.1, .4, .6, .9])
    m = aa._bin_metrics(y, p)
    assert m["accuracy"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["pr_auc_average_precision"] == 1.0
    assert 0 <= m["brier_score"] <= 1
    assert m["log_loss"] > 0

def test_existing_models_and_scenario_a_mapping_are_preserved():
    # These are repository baseline artifacts; this test is deliberately read-only.
    assert KMEANS.exists() and OLD_SUPERVISED.exists()
    before = (_sha(KMEANS), _sha(OLD_SUPERVISED), _sha(SCORER))
    assert before[0] == "6650ca30f84eeed564b4c17f3ea4c035d71932fd2a740b2aff9949f0c3ed36fc"
    assert before[1] == "601d346298dc9a8f6bc5adba06952966c3048ad92931d67a055f6a8dad5cc07e"
    metadata = json.loads((ROOT / "models/financial_inclusion/component02_kmeans_k5_stage2os_metadata.json").read_text(encoding="utf-8"))
    assert metadata["feature_columns"] == ["connectivity__score", "financial_access__score", "digital_financial_usage__score", "digital_safety__score", "financial_resilience__score"]
    source = SCORER.read_text(encoding="utf-8")
    assert '"connectivity__score"' in source
    assert '"financial_resilience__score"' in source
    summary = json.loads((REPORT / "457_supervised_learning_redesign_summary.json").read_text(encoding="utf-8"))
    assert summary["old_cluster_experiment_preserved"] is True
    assert summary["unverified_receive_wages_or_transfers_used"] is False
    assert before == (_sha(KMEANS), _sha(OLD_SUPERVISED), _sha(SCORER))

