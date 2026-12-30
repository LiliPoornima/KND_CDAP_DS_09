from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "financial_inclusion"))

from c02_stage2o_t_customer_profile_pipeline import (  # noqa: E402
    FEATURE_ORDER,
    INPUT_VARIABLES,
    calculate_customer_dimension_scores,
    load_profile_model,
    predict_customer_profile,
    predict_customer_profiles_batch,
    validate_customer_inputs,
)


@pytest.fixture(scope="module")
def real_record():
    path = ROOT / "data" / "financial_inclusion" / "processed" / "fi_component02_final_5d_cohort.csv"
    cohort = pd.read_csv(path, usecols=["wpid_random"] + INPUT_VARIABLES, low_memory=False)
    features = pd.read_csv(
        ROOT / "data" / "financial_inclusion" / "processed" / "fi_component02_final_features.csv",
        usecols=["wpid_random"] + FEATURE_ORDER, low_memory=False,
    )
    eligible = cohort.merge(features, on="wpid_random", validate="one_to_one")
    eligible = eligible[eligible[FEATURE_ORDER].notna().all(axis=1)]
    return eligible.iloc[0][INPUT_VARIABLES].to_dict()


@pytest.fixture(scope="module")
def model_bundle():
    model, metadata = load_profile_model()
    return model, metadata


def test_valid_complete_response_set(real_record):
    scores = calculate_customer_dimension_scores(real_record)
    assert all(scores[feature] is not None for feature in FEATURE_ORDER)


def test_valid_non_substantive_responses_are_not_zero(real_record):
    case = dict(real_record)
    case.update(anydigpayment=0, pay_utilities=3, receive_wages=2, receive_transfers=1, domestic_remittances=2)
    scores = calculate_customer_dimension_scores(case)
    assert scores["digital_financial_usage__valid_items"] >= 3


def test_conditional_questions_not_asked_remain_missing(real_record):
    case = dict(real_record)
    case.update(con18=1, con19=None, con21=2, con23=2, saved=0, fin24a=None, fin24b=1)
    scores = calculate_customer_dimension_scores(case)
    assert scores["digital_safety__valid_items"] == 3
    assert scores["financial_resilience__valid_items"] == 2


def test_invalid_response_code_rejected(real_record):
    case = dict(real_record)
    case["con9"] = 99
    with pytest.raises(ValueError, match="Invalid response code"):
        validate_customer_inputs(case)


def test_missing_required_input_rejected(real_record):
    case = dict(real_record)
    case.pop("con1")
    with pytest.raises(ValueError, match="Missing required input"):
        validate_customer_inputs(case)


def test_dimension_scores_are_bounded(real_record):
    scores = calculate_customer_dimension_scores(real_record)
    assert all(0 <= scores[feature] <= 1 for feature in FEATURE_ORDER)


def test_feature_order_is_enforced(model_bundle):
    from c02_stage2o_s_profile_predictor import predict_profile

    model, metadata = model_bundle
    with pytest.raises(ValueError, match="exact saved order"):
        predict_profile(model, metadata, [0.2] * 5, feature_names=list(reversed(FEATURE_ORDER)))


def test_profile_id_and_name_match_metadata(real_record, model_bundle):
    result = predict_customer_profile(real_record, *model_bundle)
    expected = model_bundle[1]["profile_id_mapping"][str(result["cluster_id"])]
    assert result["profile_id"] == expected["profile_id"]
    assert result["profile_name"] == expected["profile_name"]


def test_single_customer_prediction(real_record, model_bundle):
    result = predict_customer_profile(real_record, *model_bundle)
    assert result["status"] == "success"
    assert result["distance_to_assigned_centroid"] >= 0


def test_batch_prediction(real_record, model_bundle):
    frame = pd.DataFrame([real_record, real_record], columns=INPUT_VARIABLES)
    result = predict_customer_profiles_batch(frame, *model_bundle)
    assert len(result) == 2
    assert result["status"].eq("success").all()


def test_prediction_is_reproducible(real_record, model_bundle):
    assert predict_customer_profile(real_record, *model_bundle) == predict_customer_profile(real_record, *model_bundle)


def test_real_record_reconciles_with_approved_scenario_a(real_record):
    scores = calculate_customer_dimension_scores(real_record)
    features = pd.read_csv(ROOT / "data" / "financial_inclusion" / "processed" / "fi_component02_final_features.csv", low_memory=False)
    cohort = pd.read_csv(ROOT / "data" / "financial_inclusion" / "processed" / "fi_component02_final_5d_cohort.csv", usecols=["wpid_random"] + INPUT_VARIABLES, low_memory=False)
    # Fixture values are sourced from the first row; locate by exact response values without exposing an ID.
    mask = pd.Series(True, index=cohort.index)
    for name in INPUT_VARIABLES:
        value = real_record[name]
        mask &= cohort[name].isna() if pd.isna(value) else cohort[name].eq(value)
    row_index = cohort.index[mask][0]
    respondent_id = cohort.loc[row_index, "wpid_random"]
    expected = features.loc[features.wpid_random == respondent_id, FEATURE_ORDER].iloc[0]
    assert all(abs(scores[name] - expected[name]) <= 1e-12 for name in FEATURE_ORDER)

def test_digital_usage_requires_three_valid_items(real_record):

    case = dict(real_record)

    # Keep only two valid Digital Financial Usage responses.
    case.update({
        "anydigpayment": 1,
        "pay_utilities": 1,
        "receive_wages": None,
        "receive_transfers": None,
        "domestic_remittances": None,
    })

    scores = calculate_customer_dimension_scores(case)

    assert scores["digital_financial_usage__valid_items"] == 2
    assert scores["digital_financial_usage__score"] is None