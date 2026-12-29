import json
from pathlib import Path

import pandas as pd

from scripts.financial_inclusion import c02_stage2o_t_customer_profile_pipeline as pipeline
from scripts.financial_inclusion import c02_stage2o_w_assessment_form_specification as spec


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "outputs/financial_inclusion/reports/39_customer_assessment_form_specification"
SCHEMA = REPORTS / "418_customer_assessment_form_schema.json"


def _report(name):
    return pd.read_csv(REPORTS / name)


def test_every_scored_variable_has_a_dimension_mapping():
    mapping = _report("412_form_to_scoring_mapping.csv")
    assert set(mapping.scoring_variable) == {v for values in pipeline.SCORE_DIMENSIONS.values() for v in values}
    assert mapping.dimension_score_column.notna().all()


def test_constructed_variables_are_documented_without_invented_recipes():
    register = _report("411_final_19_variable_verification.csv").set_index("variable_name")
    for variable in spec.CONSTRUCTED:
        assert register.loc[variable, "upstream_or_derivation"]
    assert register.loc["anydigpayment", "verification_status"] == "CONSTRUCTED_SOURCE_RECIPE_UNRESOLVED"


def test_con1_is_not_in_connectivity_scoring():
    assert "con1" not in pipeline.SCORE_DIMENSIONS["connectivity__score"]
    row = _report("411_final_19_variable_verification.csv").set_index("variable_name").loc["con1"]
    assert not bool(row.scenario_a_scoring)


def test_required_internet_upstream_questions_are_present():
    questions = _report("410_form_question_catalogue.csv")
    assert {"con24", "con25"}.issubset(set(questions.source_variable))


def test_conditional_rules_point_to_known_variables():
    logic = _report("413_conditional_question_logic.csv")
    assert {"con19", "con25", "fin24a"}.issubset(set(logic.child_variable))
    assert logic.display_condition.str.len().gt(0).all()


def test_response_codes_match_pipeline_domains():
    register = _report("411_final_19_variable_verification.csv").set_index("variable_name")
    for variable, domain in pipeline.RESPONSE_DOMAINS.items():
        codes = {item["code"] for item in json.loads(register.loc[variable, "response_codes_json"])}
        assert codes == domain


def test_missing_and_non_substantive_states_are_distinct_from_no():
    response = _report("414_response_code_dictionary.csv")
    states = set(response.loc[response.variable_name.eq("form_response_state"), "response_code"])
    assert {"DK", "REFUSED", "NOT_APPLICABLE", "NOT_ASKED", "MISSING"}.issubset(states)
    assert "No" not in states


def test_not_asked_is_not_projected_to_a_negative_response():
    response = _report("414_response_code_dictionary.csv")
    row = response[(response.variable_name == "form_response_state") & (response.response_code == "NOT_ASKED")].iloc[0]
    assert row.pipeline_projection.startswith("None")


def test_form_schema_is_valid_json_and_has_sections():
    data = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert data["schema_version"] == spec.VERSION
    assert data["sections"]


def test_all_form_question_ids_are_unique():
    questions = _report("410_form_question_catalogue.csv")
    assert questions.question_id.is_unique


def test_each_dimension_preserves_two_item_minimum():
    mapping = _report("412_form_to_scoring_mapping.csv")
    assert set(mapping.minimum_valid_items) == {2}


def test_prepared_cohort_scoring_reconciliation_has_zero_mismatches():
    checks = _report("416_form_scoring_reconciliation.csv").set_index("check")
    assert checks.loc["Prepared 62,919-row scorer reproduction", "status"] == "PASS"
    assert int(checks.loc["Prepared 62,919-row scorer reproduction", "mismatch_count"]) == 0


def test_profile_assignments_match_existing_kmeans_output():
    checks = _report("416_form_scoring_reconciliation.csv").set_index("check")
    row = checks.loc["K-Means assignment consistency on reconciled scores"]
    assert row.status == "PASS"
    assert int(row.mismatch_count) == 0


def test_internet_use_derivation_reconciles_against_raw_records():
    raw = pd.read_csv(spec.RAW_LABELLED, low_memory=False, usecols=["internet_use", "con24", "con25"])
    derived = raw.con24.eq(1) | raw.con25.eq(1)
    assert (derived.astype("int8") == raw.internet_use.astype("int8")).all()


def test_anydigpayment_is_marked_unresolved_not_guessed():
    checks = _report("416_form_scoring_reconciliation.csv").set_index("check")
    assert checks.loc["anydigpayment exact upstream item construction", "status"] == "UNRESOLVED"


def test_no_sensitive_credentials_are_requested():
    labels = " ".join(_report("410_form_question_catalogue.csv").visible_label).lower()
    assert not any(word in labels for word in ["enter your pin", "enter your password", "what is your password", "otp", "account number"])


def test_customer_identifiers_are_not_model_features():
    data = json.loads(SCHEMA.read_text(encoding="utf-8"))
    features = set(data["model_inputs"]["scoring_variables"])
    assert not features.intersection({"name", "national_id", "phone_number", "account_number"})

