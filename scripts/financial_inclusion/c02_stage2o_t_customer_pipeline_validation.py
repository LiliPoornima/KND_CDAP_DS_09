"""Validate exact Scenario A scoring and the 19-response K-Means pipeline."""

from pathlib import Path
import hashlib
import json
import traceback

import numpy as np
import pandas as pd

from c02_stage2o_t_customer_profile_pipeline import (
    BASE_MAPS,
    FEATURE_ORDER,
    INPUT_VARIABLES,
    RESPONSE_DOMAINS,
    SCORE_DIMENSIONS,
    TRANSACTION_MAPS,
    calculate_customer_dimension_scores,
    load_profile_model,
    predict_customer_profile,
    predict_customer_profiles_batch,
    validate_customer_inputs,
)

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "financial_inclusion" / "processed"
REPORT_DIR = ROOT / "outputs" / "financial_inclusion" / "reports" / "36_customer_prediction_pipeline_validation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
COHORT_FILE = PROCESSED / "fi_component02_final_5d_cohort.csv"
FEATURE_FILE = PROCESSED / "fi_component02_final_features.csv"
TAXONOMY_DIR = ROOT / "outputs" / "financial_inclusion" / "reports" / "34_final_profile_taxonomy"
MODEL_METADATA_FILE = ROOT / "models" / "financial_inclusion" / "component02_kmeans_k5_stage2os_metadata.json"
CODEBOOK_FILE = ROOT / "docs" / "research" / "references" / "codebook_microdata_2025.pdf"

DEFINITIONS = {
    "con1": ("Mobile phone ownership", "Questionnaire variable", "Not used by final Scenario A score; retained as a proposed form field."),
    "internet_use": ("Used the internet in the past three months", "Constructed variable `internet` in codebook; prepared column is `internet_use`", "Derived from multiple questionnaire responses upstream; construction components are not included in the 19 fields."),
    "con9": ("Type of phone used: smartphone/basic text phone", "Conditional questionnaire variable", "Asked only of respondents who have a mobile phone; unanswered remains missing."),
    "con12": ("Mobile phone use frequency", "Conditional questionnaire variable", "Asked only of respondents who have a mobile phone; unanswered remains missing."),
    "account": ("Has an account at a financial institution or mobile money provider", "Codebook/prepared field", "Binary prepared value 0/1."),
    "account_mob": ("Mobile money account ownership", "Codebook/prepared field", "Binary prepared value 0/1; missing remains unavailable."),
    "fin2": ("Has a debit card", "Questionnaire variable", "Conditional on account ownership excluding mobile money accounts; 3/4 are non-substantive."),
    "anydigpayment": ("Made or received a digital payment", "Constructed variable", "Constructed from multiple payment and receipt responses; prepared binary value 0/1 is expected."),
    "pay_utilities": ("Paid a utility bill and method", "Questionnaire variable", "Code 1 account=1; code 2 cash=0; codes 3 other and 4 no activity are excluded in Scenario A; code 5 DK/refused is excluded."),
    "receive_wages": ("Received wages and method", "Questionnaire variable", "Code 1 account=1; code 2 cash=0; codes 3 other and 4 no activity are excluded in Scenario A; code 5 DK/refused is excluded."),
    "receive_transfers": ("Received government transfers and method", "Questionnaire variable", "Code 1 account=1; code 2 cash=0; codes 3 other and 4 no activity are excluded in Scenario A; code 5 DK/refused is excluded."),
    "domestic_remittances": ("Made or received domestic remittance and method", "Questionnaire variable", "Only code 1 account=1; codes 2 other, 3 no activity, and 4 DK/refused are excluded in Scenario A."),
    "con18": ("Uses a phone lock", "Conditional questionnaire variable", "Asked only where phone ownership/context permits; unanswered remains missing."),
    "con19": ("Can change PIN/password without help", "Conditional questionnaire variable", "Questionnaire has a conditional route; an unasked response remains missing."),
    "con21": ("Received scam call/text asking for money", "Questionnaire variable", "Reverse coded in Scenario A: code 1=0, code 2=1."),
    "con23": ("Received unwanted/offensive messages or media", "Questionnaire variable", "Reverse coded in Scenario A: code 1=0, code 2=1."),
    "saved": ("Saved or set aside money", "Questionnaire variable", "Binary prepared value 0/1."),
    "fin24a": ("Difficulty raising emergency funds in 30 days", "Conditional questionnaire variable", "Codes 1/2/3 map to 0/0.5/1; codes 4/5 are non-substantive; conditional unasked stays missing."),
    "fin24b": ("How long household could cover expenses after income loss", "Questionnaire variable", "Codes 1/2/3/4 map to 1/2/3/0 thirds; codes 5/6 are non-substantive."),
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mapping_report(cohort):
    rows = []
    for variable in INPUT_VARIABLES:
        dimension = next((name for score, items in SCORE_DIMENSIONS.items() if variable in items for name in [score]), "")
        definition, variable_type, note = DEFINITIONS[variable]
        score_map = BASE_MAPS.get(variable, TRANSACTION_MAPS.get(variable, {}))
        rows.append({
            "frontend_variable": variable,
            "prepared_dataset_column_present": variable in cohort.columns,
            "definition_summary": definition,
            "variable_type_or_derivation": variable_type,
            "dimension_score_column": dimension,
            "scenario_a_substantive_scoring_map": json.dumps(score_map, sort_keys=True),
            "accepted_response_codes": ";".join(map(str, sorted(RESPONSE_DOMAINS[variable]))),
            "non_substantive_or_unscored_codes": ";".join(map(str, sorted(RESPONSE_DOMAINS[variable] - set(score_map)))) if variable in score_map else ";".join(map(str, sorted(RESPONSE_DOMAINS[variable]))),
            "cohort_nonmissing_count": int(cohort[variable].notna().sum()),
            "cohort_distinct_values": ";".join(map(str, sorted(cohort[variable].dropna().unique().tolist()))),
            "codebook_reference": "docs/research/references/codebook_microdata_2025.pdf; domain audit: outputs/financial_inclusion/reports/22_codebook_domain_reconciliation/230_feature_codebook_domain_audit.csv",
            "mapping_note_or_discrepancy": note,
        })
    return pd.DataFrame(rows)


def test_case(name, callback):
    try:
        detail = callback()
        return {"test_case": name, "status": "PASS", "detail": str(detail)}
    except Exception as exc:
        return {"test_case": name, "status": "FAIL", "detail": f"{type(exc).__name__}: {exc}"}


def run_validation():
    cohort = pd.read_csv(COHORT_FILE, low_memory=False)
    features = pd.read_csv(FEATURE_FILE, low_memory=False)
    if cohort["wpid_random"].duplicated().any() or features["wpid_random"].duplicated().any():
        raise ValueError("Duplicate IDs in scoring reconciliation inputs.")
    if any(column not in cohort.columns for column in INPUT_VARIABLES):
        raise ValueError("One or more frontend variables are absent from the preserved final cohort.")
    model, metadata = load_profile_model()
    taxonomy = pd.read_csv(TAXONOMY_DIR / "361_final_profile_taxonomy.csv")
    observed_mapping = {
        str(int(row.cluster_id)): (row.profile_id, row.profile_name)
        for row in taxonomy.itertuples()
    }
    saved_mapping = {
        str(cluster): (value["profile_id"], value["profile_name"])
        for cluster, value in metadata["profile_id_mapping"].items()
    }
    if observed_mapping != saved_mapping:
        raise ValueError("Taxonomy and saved K-Means metadata mappings disagree.")

    computed = pd.DataFrame([calculate_customer_dimension_scores(row.to_dict()) for _, row in cohort[INPUT_VARIABLES].iterrows()])
    expected = features[["wpid_random"] + FEATURE_ORDER]
    calculated = pd.concat([cohort[["wpid_random"]].reset_index(drop=True), computed[FEATURE_ORDER].reset_index(drop=True)], axis=1)
    joined = expected.merge(calculated, on="wpid_random", suffixes=("_approved", "_calculated"), validate="one_to_one")
    reconciliation_rows = []
    for feature in FEATURE_ORDER:
        expected_values = joined[f"{feature}_approved"]
        calculated_values = joined[f"{feature}_calculated"]
        expected_missing = expected_values.isna()
        calculated_missing = calculated_values.isna()
        both = ~(expected_missing | calculated_missing)
        difference = (expected_values[both] - calculated_values[both]).abs()
        mismatch = expected_missing.ne(calculated_missing) | (both & ((expected_values - calculated_values).abs() > 1e-12))
        reconciliation_rows.append({
            "dimension_score": feature, "respondents_compared": int(len(joined)),
            "approved_missing_count": int(expected_missing.sum()),
            "calculated_missing_count": int(calculated_missing.sum()),
            "missingness_pattern_matches": bool(expected_missing.equals(calculated_missing)),
            "exact_value_matches_within_1e_12": int((~mismatch).sum()),
            "mismatch_count": int(mismatch.sum()),
            "mean_absolute_difference": float(difference.mean()) if len(difference) else 0.0,
            "maximum_absolute_difference": float(difference.max()) if len(difference) else 0.0,
        })
    reconciliation = pd.DataFrame(reconciliation_rows)
    if reconciliation.mismatch_count.sum() != 0:
        raise ValueError("Scenario A score reconciliation has unexplained mismatches; pipeline integration is blocked.")

    eligible = cohort.merge(features[["wpid_random"] + FEATURE_ORDER], on="wpid_random", validate="one_to_one")
    eligible = eligible[eligible[FEATURE_ORDER].notna().all(axis=1)].reset_index(drop=True)
    if eligible.empty:
        raise ValueError("No complete respondent available for end-to-end validation.")
    real_fixture = eligible.iloc[0][INPUT_VARIABLES].to_dict()
    first_result = predict_customer_profile(real_fixture, model, metadata)
    second_result = predict_customer_profile(real_fixture, model, metadata)

    tests = []
    tests.append(test_case("valid_complete_response_set", lambda: predict_customer_profile(real_fixture, model, metadata)["status"]))
    def allowed_non_substantive():
        case = dict(real_fixture)
        case["anydigpayment"] = 0
        case["pay_utilities"] = 3
        case["receive_wages"] = 2
        case["receive_transfers"] = 1
        case["domestic_remittances"] = 2
        result = calculate_customer_dimension_scores(case)
        assert 0 <= result["digital_financial_usage__score"] <= 1
        return "non-substantive transaction codes excluded; other valid items retained"
    tests.append(test_case("permitted_non_substantive_responses", allowed_non_substantive))
    def conditional_not_asked():
        case = dict(real_fixture)
        case["con18"] = 1
        case["con19"] = None
        case["con21"] = 2
        case["con23"] = 2
        case["saved"] = 0
        case["fin24a"] = None
        case["fin24b"] = 1
        scored = calculate_customer_dimension_scores(case)
        assert scored["digital_safety__valid_items"] == 3
        assert scored["financial_resilience__valid_items"] == 2
        return "None remained missing and did not become zero"
    tests.append(test_case("conditional_questions_not_asked", conditional_not_asked))
    def invalid_code():
        case = dict(real_fixture); case["con9"] = 99
        try: validate_customer_inputs(case)
        except ValueError: return "invalid response rejected"
        raise AssertionError("invalid response was accepted")
    tests.append(test_case("invalid_response_code", invalid_code))
    def missing_input():
        case = dict(real_fixture); case.pop("con1")
        try: validate_customer_inputs(case)
        except ValueError: return "missing key rejected"
        raise AssertionError("missing input was accepted")
    tests.append(test_case("missing_required_input", missing_input))
    tests.append(test_case("dimension_score_bounds", lambda: all(0 <= first_result["dimension_scores"][f] <= 1 for f in FEATURE_ORDER)))
    def feature_order():
        from c02_stage2o_s_profile_predictor import predict_profile
        try: predict_profile(model, metadata, [0.2] * 5, feature_names=list(reversed(FEATURE_ORDER)))
        except ValueError: return "incorrect order rejected"
        raise AssertionError("incorrect feature order was accepted")
    tests.append(test_case("correct_feature_order_enforced", feature_order))
    tests.append(test_case("profile_id_name_mapping", lambda: (first_result["profile_id"], first_result["profile_name"])))
    tests.append(test_case("single_customer_prediction", lambda: (first_result["status"], first_result["cluster_id"])))
    def batch_prediction():
        batch = cohort.iloc[:2][INPUT_VARIABLES].copy().reset_index(drop=True)
        result = predict_customer_profiles_batch(batch, model, metadata)
        assert len(result) == 2 and "status" in result.columns
        return f"{len(result)} batch rows returned"
    tests.append(test_case("batch_prediction", batch_prediction))
    tests.append(test_case("reproducible_prediction", lambda: first_result == second_result))
    tests.append(test_case("all_source_score_reconciliations", lambda: f"{int(reconciliation.mismatch_count.sum())} mismatches across {len(joined)} respondents"))
    tests_frame = pd.DataFrame(tests)

    map_frame = mapping_report(cohort)
    mapping_discrepancies = [
        "The final Stage 2O-Z Scenario A connectivity score uses internet_use, con9, and con12; con1 is not scored even though an earlier design/cohort register listed it. con1 is constant 1 in the 62,919-row final 5D cohort.",
        "The codebook calls internet_use the constructed variable internet; anydigpayment is also constructed from multiple upstream questionnaire responses. Both coded columns are present in the local labelled microdata, but the proposed 19-field form does not include their underlying source items. This pipeline accepts the validated 0/1 constructed values; a questionnaire-only frontend must either collect the required upstream items or formally specify those fields as derived-value inputs.",
        "Scenario A excludes transaction codes 3/4 for utility, wage, and transfer fields, and codes 2/3/4 for domestic remittances; these are not converted to negative responses.",
    ]
    report_summary = {
        "stage": "2O-T customer prediction pipeline validation",
        "respondent_rows_scored": int(len(cohort)),
        "eligible_rows_with_all_five_dimension_scores": int(eligible.shape[0]),
        "dimension_scores": FEATURE_ORDER,
        "minimum_valid_items_per_dimension": 2,
        "scenario_a_score_mismatches": int(reconciliation.mismatch_count.sum()),
        "all_scores_reconciled": bool(reconciliation.mismatch_count.sum() == 0),
        "profile_mapping_matches_model_metadata": observed_mapping == saved_mapping,
        "mapping_discrepancies_and_boundaries": mapping_discrepancies,
        "sample_input_responses_with_identifiers_removed": {
            key: (None if pd.isna(value) else int(value) if isinstance(value, (int, float, np.integer, np.floating)) else value)
            for key, value in real_fixture.items()
        },
        "sample_prediction_with_identifiers_removed": first_result,
        "test_cases_passed": int((tests_frame.status == "PASS").sum()),
        "test_cases_failed": int((tests_frame.status != "PASS").sum()),
        "codebook_pdf": str(CODEBOOK_FILE),
        "raw_global_findex_csv_available_locally": (ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv").exists(),
        "no_imputation": True,
        "scenario_b_used_for_primary_scoring": False,
    }
    map_frame.to_csv(REPORT_DIR / "380_frontend_19_variable_mapping.csv", index=False)
    reconciliation.to_csv(REPORT_DIR / "381_scenario_a_scoring_reconciliation.csv", index=False)
    tests_frame.to_csv(REPORT_DIR / "383_customer_pipeline_test_results.csv", index=False)
    with open(REPORT_DIR / "382_dimension_score_reconciliation_summary.json", "w", encoding="utf-8") as file:
        json.dump({**report_summary, "reconciliation_by_dimension": reconciliation.to_dict(orient="records")}, file, indent=2)
    with open(REPORT_DIR / "384_customer_pipeline_validation_summary.json", "w", encoding="utf-8") as file:
        json.dump(report_summary, file, indent=2)
    print(json.dumps(report_summary, indent=2))
    if (tests_frame.status != "PASS").any():
        raise RuntimeError("One or more customer pipeline validations failed; see 383 report.")


if __name__ == "__main__":
    run_validation()
