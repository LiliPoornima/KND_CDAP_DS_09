import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/financial_inclusion/c02_stage2o_y_authoritative_source_recovery.py"
spec = importlib.util.spec_from_file_location("stage2oy", SCRIPT)
stage2oy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage2oy)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_source_inventory_complete_and_hashed():
    stage2oy.main()
    p = ROOT / "outputs/financial_inclusion/reports/41_authoritative_source_recovery/430_world_bank_source_inventory.csv"
    inventory = pd.read_csv(p)
    downloaded = inventory[inventory.local_file.str.replace("\\\\", "/", regex=True).str.startswith("data/")]
    assert len(downloaded) == 6
    assert downloaded.sha256.str.fullmatch(r"[0-9a-f]{64}").all()
    assert downloaded.source_url.notna().all() and downloaded.download_date.eq("2026-12-29").all()
    for row in downloaded.itertuples():
        assert (ROOT / row.local_file).exists()
        assert _sha(ROOT / row.local_file) == row.sha256


def test_official_package_contains_expected_source_scripts_and_missing_macros_are_not_filled_in():
    z = zipfile.ZipFile(stage2oy.REF / "global_findex_2025_reproducibility.zip")
    names = {Path(n).name for n in z.namelist()}
    assert {"Findex_Questionnaire.R", "ID_Questionnaire.R", "AD_2024.R", "TS_Summary.R", "Constructed_Variables.R", "Time_Series_Variables.R"}.issubset(names)
    full_code = "\n".join((stage2oy.CODE / f).read_text(encoding="utf-8", errors="replace") for f in ["AD_2024.R", "Constructed_Variables.R", "Time_Series_Variables.R"])
    assert "acc24any = case_when" in full_code
    assert "ts_digpay_imputed = case_when" in full_code
    assert "ts_anysavings = case_when" in full_code
    assert "ts_wg_dig" not in full_code and "ts_gt_dig" not in full_code
    assert stage2oy.VARS["receive_wages"][3] == "UNRESOLVED_SOURCE_DEFINITION"
    assert stage2oy.VARS["receive_transfers"][3] == "UNRESOLVED_SOURCE_DEFINITION"


def test_exact_source_variable_references_and_status_contract():
    assert "acc24any" in stage2oy.VARS["account"][1]
    assert "acc24mob" in stage2oy.VARS["account_mob"][1]
    assert "ts_digpay_imputed" in stage2oy.VARS["anydigpayment"][1]
    assert "fin_SRrem_dig" in stage2oy.VARS["domestic_remittances"][1]
    assert "ts_anysavings" in stage2oy.VARS["saved"][1]
    assert set(stage2oy.DIRECT) == {"con1", "con9", "con12", "fin2", "con18", "con19", "con21", "con23", "fin24a", "fin24b"}
    assert stage2oy.DIRECT["con1"][0] == "CONTEXT_ONLY"


def test_formula_reconciliations_preserve_target_missing_and_internet_baseline():
    raw = pd.read_csv(stage2oy.RAW, low_memory=False)
    internet = pd.read_csv(stage2oy.W_REPORT / "424_source_reconciliation_results.csv")
    assert int(internet.loc[internet.variable == "internet_use", "n_comparable"].iloc[0]) == 144090
    assert int(internet.loc[internet.variable == "internet_use", "mismatches"].iloc[0]) == 0
    account_rows = pd.read_csv(ROOT / "outputs/financial_inclusion/reports/41_authoritative_source_recovery/435_raw_data_formula_reconciliation.csv")
    account = account_rows[account_rows.variable == "account"].iloc[0]
    assert int(account.total_records) == 144090 and int(account.mismatches) == 0
    saved_rebuilt = raw[["fin17a", "fin17b", "fin17c", "fin17f", "fin18"]].eq(1).any(axis=1).astype(int)
    eligible = raw.saved.notna()
    assert int(eligible.sum()) == 102954
    assert int((saved_rebuilt[eligible] != raw.loc[eligible, "saved"].astype(int)).sum()) == 0
    assert int((~eligible).sum()) == 41136
    assert raw.loc[~eligible, "saved"].isna().all()


def test_skip_states_no_invented_questions_and_final_contract_blockers():
    stage2oy.main()
    out = ROOT / "outputs/financial_inclusion/reports/41_authoritative_source_recovery"
    routes = pd.read_csv(out / "434_respondent_universe_and_routing.csv")
    assert routes.loc[routes.variable == "receive_wages", "missing_policy"].str.contains("guessing").any()
    blockers = pd.read_csv(out / "437_remaining_source_blockers.csv")
    assert set(blockers.variable) == {"receive_wages", "receive_transfers", "empirical raw reconstructions"}
    contract = pd.read_csv(out / "436_final_assessment_input_contract.csv")
    assert contract.loc[contract.input == "con1", "field_status"].iloc[0] == "CONTEXT_ONLY"
    assert contract.loc[contract.input == "receive_wages", "field_status"].iloc[0] == "BLOCKED"
    assert contract.loc[contract.input == "receive_transfers", "field_status"].iloc[0] == "BLOCKED"
    state = contract[contract.input == "response_state"].iloc[0]
    assert "DK, Refused, Not applicable, Not asked, and missing separately" in state.bank_officer_action
    q = pd.read_csv(out / "432_upstream_question_catalogue.csv")
    assert not q.question_or_indicator_wording.str.contains("hypothetical invented question", case=False).any()
    assert not q.question_ids.str.startswith("Q_").any()
    assert (stage2oy.REF / "findex_2025_questionnaire.pdf").stat().st_size > 1000
    assert (stage2oy.REF / "findex_2025_connectivity_questionnaire.pdf").stat().st_size > 1000


def test_scenario_a_kmeans_compatibility_and_model_artifacts_unchanged():
    from scripts.financial_inclusion import c02_stage2o_t_customer_profile_pipeline as pipeline
    model_hash = _sha(pipeline.MODEL_PATH)
    scoring_source = ROOT / "scripts/financial_inclusion/c02_stage2o_t_customer_profile_pipeline.py"
    scoring_hash = _sha(scoring_source)
    assert len(pipeline.INPUT_VARIABLES) == 19
    assert "con1" not in pipeline.SCORE_DIMENSIONS["connectivity__score"]
    assert pipeline.BASE_MAPS["internet_use"] == {0: 0.0, 1: 1.0}
    assert pipeline.TRANSACTION_MAPS["pay_utilities"] == {1: 1.0, 2: 0.0}
    row = {v: None for v in pipeline.INPUT_VARIABLES}
    row.update({"internet_use":1,"con9":1,"con12":1,"account":1,"account_mob":1,"fin2":1,"anydigpayment":1,"pay_utilities":1,"receive_wages":1,"receive_transfers":1,"domestic_remittances":1,"con18":1,"con19":1,"con21":2,"con23":2,"saved":1,"fin24a":3,"fin24b":4})
    scored = pipeline.calculate_customer_dimension_scores(row)
    assert set(pipeline.FEATURE_ORDER).issubset(scored)
    model, _ = pipeline.load_profile_model()
    assert len(model.predict([[scored[x] for x in pipeline.FEATURE_ORDER]])) == 1
    assert _sha(pipeline.MODEL_PATH) == model_hash
    assert _sha(scoring_source) == scoring_hash


def test_summary_marks_partial_and_schema_versions_change_reason():
    stage2oy.main()
    out = ROOT / "outputs/financial_inclusion/reports/41_authoritative_source_recovery"
    summary = json.loads((out / "438_stage2oy_summary.json").read_text(encoding="utf-8"))
    assert summary["completion_decision"] == "SOURCE_RECOVERY_PARTIALLY_COMPLETE"
    assert summary["assessment_contract"] == "NOT_FIELD_READY"
    schema = json.loads((ROOT / "data/financial_inclusion/reference/component02_customer_assessment_form_schema_v2.0.json").read_text(encoding="utf-8"))
    assert schema["supersedes"] == "2O-W-v1.0"
    assert "account_mob" in schema["source_recovery_note"]
    questions = {
        question["source_variable"]: question
        for section in schema["sections"]
        for question in section["questions"]
    }
    assert [option["code"] for option in questions["con24"]["options"]] == [1, 2, 3, 4]
    assert questions["con25"]["visibility_rule"] == "Display only when con24=2,3,4"

