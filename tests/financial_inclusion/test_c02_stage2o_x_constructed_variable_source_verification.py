import importlib.util
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/financial_inclusion/c02_stage2o_x_constructed_variable_source_verification.py"
spec = importlib.util.spec_from_file_location("stage2ox", SCRIPT)
stage2ox = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage2ox)


def test_register_contains_exact_nine_constructed_inputs():
    assert set(stage2ox.CONSTRUCTED) == set(stage2ox.EVIDENCE)
    assert len(stage2ox.CONSTRUCTED) == 9
    assert stage2ox.EVIDENCE["internet_use"][1] == "con24 == 1 OR con25 == 1"
    assert "ts_digpay_imputed" in stage2ox.EVIDENCE["anydigpayment"][0]


def test_missing_and_not_asked_are_not_recast_as_negative():
    rows = pd.read_csv(ROOT / "outputs/financial_inclusion/reports/40_constructed_variable_source_verification/425_assessment_input_contract.csv")
    states = rows[rows.input == "response state envelope"].iloc[0]
    assert states.field_readiness == "REQUIRED"
    assert "distinctly" in states.officer_enters
    assert "NOT_ASKED" in (ROOT / "outputs/financial_inclusion/reports/40_constructed_variable_source_verification/423_source_skip_logic.csv").read_text(encoding="utf-8-sig")


def test_context_field_is_not_scored_in_existing_pipeline():
    source = (ROOT / "scripts/financial_inclusion/c02_stage2o_t_customer_profile_pipeline.py").read_text(encoding="utf-8")
    assert '"con1"' in source
    assert '"connectivity__score": ["internet_use", "con9", "con12"]' in source
    assert "con1" not in stage2ox.CONSTRUCTED


def test_existing_scenario_a_and_kmeans_contracts_remain_compatible():
    from scripts.financial_inclusion import c02_stage2o_t_customer_profile_pipeline as pipeline
    assert len(pipeline.INPUT_VARIABLES) == 19
    assert "con1" not in pipeline.SCORE_DIMENSIONS["connectivity__score"]
    assert pipeline.MODEL_PATH.exists()
    sample = {v: None for v in pipeline.INPUT_VARIABLES}
    sample.update({"internet_use": 1, "con9": 1, "con12": 1, "account": 1, "account_mob": 0, "fin2": 1, "anydigpayment": 1, "pay_utilities": 1, "receive_wages": 1, "receive_transfers": 1, "domestic_remittances": 1, "con18": 1, "con19": 1, "con21": 2, "con23": 2, "saved": 1, "fin24a": 3, "fin24b": 4})
    scores = pipeline.calculate_customer_dimension_scores(sample)
    assert set(pipeline.FEATURE_ORDER).issubset(scores)
    model, _ = pipeline.load_profile_model()
    prediction = model.predict([[scores[c] for c in pipeline.FEATURE_ORDER]])
    assert len(prediction) == 1


def test_raw_reconciliation_and_stage_outputs():
    stage2ox.main()
    out = ROOT / "outputs/financial_inclusion/reports/40_constructed_variable_source_verification"
    expected = [f"{n}_{suffix}" for n, suffix in [("420", "constructed_variable_source_register.csv"), ("421", "upstream_question_catalogue.csv"), ("422", "constructed_variable_formulas.csv"), ("423", "source_skip_logic.csv"), ("424", "source_reconciliation_results.csv"), ("425", "assessment_input_contract.csv"), ("426", "unresolved_source_blockers.csv"), ("427", "stage2ox_summary.json"), ("428", "existing_fastapi_react_architecture_review.md")]]
    assert all((out / name).exists() for name in expected)
    rec = pd.read_csv(out / "424_source_reconciliation_results.csv")
    internet = rec[rec.variable == "internet_use"].iloc[0]
    assert internet.n_raw == 144090 and int(internet.mismatches) == 0
    summary = (out / "427_stage2ox_summary.json").read_text(encoding="utf-8")
    assert '"field_ready": false' in summary

