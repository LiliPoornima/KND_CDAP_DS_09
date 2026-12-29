import json

import pytest

from scripts.financial_inclusion.c02_stage2o_v_recommendation_engine import (
    FEATURES,
    calculate_individual_dimension_gaps,
    generate_batch_recommendations,
    generate_customer_recommendations,
    load_recommendation_catalogue,
)


def _metadata():
    from scripts.financial_inclusion.c02_stage2o_v_recommendation_engine import MODEL_METADATA
    return json.loads(MODEL_METADATA.read_text(encoding="utf-8"))


def _prediction(cluster=0, scores=None, counts=None):
    metadata = _metadata()
    mapping = metadata["profile_id_mapping"][str(cluster)]
    means = metadata["overall_dimension_means"]
    scores = scores or {feature: max(0.0, float(means[feature]) - 0.1) for feature in FEATURES}
    counts = counts or {feature: 2 for feature in FEATURES}
    return {
        "status": "success", "cluster_id": cluster,
        "profile_id": mapping["profile_id"], "profile_name": mapping["profile_name"],
        "dimension_scores": scores, "dimension_valid_item_counts": counts,
    }


def test_catalogue_has_unique_ids_and_all_dimensions():
    rows = load_recommendation_catalogue()
    assert len(rows) == len({row["recommendation_id"] for row in rows})
    assert {row["dimension_score_column"] for row in rows} == set(FEATURES)


@pytest.mark.parametrize("cluster", range(5))
def test_each_saved_profile_mapping_generates_valid_results(cluster):
    result = generate_customer_recommendations(_prediction(cluster))
    assert result["profile"]["profile_id"] == _metadata()["profile_id_mapping"][str(cluster)]["profile_id"]
    assert result["status"] in {"success", "partial_assessment"}


def test_positive_gap_triggers_recommendation_and_priority():
    result = generate_customer_recommendations(_prediction())
    assert result["recommendations"]
    assert all(item["gap_evidence"]["cohort_relative_gap"] > 0 for item in result["recommendations"])
    assert all(item["gap_evidence"]["valid_item_count"] >= 2 for item in result["recommendations"])
    assert result["recommendations"][0]["priority"] == "relative_rank_1"


@pytest.mark.parametrize("offset", [-0.1, 0.0])
def test_negative_or_zero_gap_does_not_trigger(offset):
    means = _metadata()["overall_dimension_means"]
    scores = {feature: min(1.0, means[feature] - offset) for feature in FEATURES}
    result = generate_customer_recommendations(_prediction(scores=scores))
    assert result["recommendations"] == []


def test_insufficient_items_do_not_trigger_for_that_dimension():
    prediction = _prediction()
    prediction["dimension_valid_item_counts"][FEATURES[0]] = 1
    result = generate_customer_recommendations(prediction)
    assert FEATURES[0].replace("__score", "") not in {
        item["dimension"] for item in result["recommendations"]
    }
    assert result["status"] == "partial_assessment"


def test_missing_dimension_score_is_reported_as_insufficient():
    prediction = _prediction()
    prediction["dimension_scores"][FEATURES[0]] = None
    result = generate_customer_recommendations(prediction)
    assert result["dimension_assessment"]["connectivity"]["assessment_status"] == "insufficient_data"


@pytest.mark.parametrize("bad_score", [-0.01, 1.01, float("nan")])
def test_invalid_scores_raise(bad_score):
    prediction = _prediction()
    prediction["dimension_scores"][FEATURES[0]] = bad_score
    with pytest.raises(ValueError):
        calculate_individual_dimension_gaps(prediction)


def test_score_feature_order_is_enforced():
    prediction = _prediction()
    prediction["dimension_scores"] = dict(reversed(list(prediction["dimension_scores"].items())))
    with pytest.raises(ValueError):
        calculate_individual_dimension_gaps(prediction)


def test_profile_mapping_mismatch_is_rejected():
    prediction = _prediction(0)
    prediction["profile_id"] = _metadata()["profile_id_mapping"]["1"]["profile_id"]
    with pytest.raises(ValueError):
        generate_customer_recommendations(prediction)


def test_unknown_profile_id_is_rejected():
    prediction = _prediction(0)
    prediction["profile_id"] = "C02-P99"
    with pytest.raises(ValueError):
        generate_customer_recommendations(prediction)


def test_equal_gaps_share_dense_priority_rank():
    means = _metadata()["overall_dimension_means"]
    scores = {feature: means[feature] - 0.1 for feature in FEATURES}
    gaps = calculate_individual_dimension_gaps(_prediction(scores=scores))
    assert {row["support_priority"] for row in gaps} == {"relative_rank_1"}


def test_shap_is_context_only_and_cannot_change_recommendations():
    prediction = _prediction()
    baseline = generate_customer_recommendations(prediction)
    shap = {
        "profile_id": prediction["profile_id"],
        "feature_shap_probability_contributions": {feature: index / 100 for index, feature in enumerate(FEATURES)},
        "class_probabilities": {prediction["profile_id"]: 0.8},
    }
    explained = generate_customer_recommendations(prediction, shap)
    assert [row["recommendation_id"] for row in explained["recommendations"]] == [row["recommendation_id"] for row in baseline["recommendations"]]
    assert explained["model_explanation"]["available"] is True


def test_absent_or_mismatched_shap_is_gracefully_ignored():
    prediction = _prediction()
    assert not generate_customer_recommendations(prediction)["model_explanation"]["available"]
    mismatch = {"profile_id": "wrong", "feature_shap_probability_contributions": {feature: 0 for feature in FEATURES}}
    assert not generate_customer_recommendations(prediction, mismatch)["model_explanation"]["available"]


def test_contextual_catalogue_entry_is_scoped_to_matching_profile():
    prediction = _prediction(1)
    result = generate_customer_recommendations(prediction)
    connectivity = [row for row in result["recommendations"] if row["gap_evidence"] and row["dimension"] == "Digital Connectivity"]
    assert connectivity and connectivity[0]["profile_context_match"] is False


def test_catalogue_duplicate_ids_are_rejected():
    rows = load_recommendation_catalogue()
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError):
        generate_customer_recommendations(_prediction(), catalogue=rows)


def test_batch_api_matches_individual_calls():
    predictions = [_prediction(0), _prediction(1)]
    batch = generate_batch_recommendations(predictions)
    individual = [generate_customer_recommendations(item) for item in predictions]
    assert batch == individual


def test_batch_shap_length_must_match():
    with pytest.raises(ValueError):
        generate_batch_recommendations([_prediction()], [])


def test_result_is_json_serialisable_and_repeatable():
    prediction = _prediction(2)
    first = generate_customer_recommendations(prediction)
    second = generate_customer_recommendations(prediction)
    assert json.loads(json.dumps(first)) == json.loads(json.dumps(second))


def test_all_dimensions_with_insufficient_counts_yield_no_recommendations():
    prediction = _prediction(counts={feature: 1 for feature in FEATURES})
    result = generate_customer_recommendations(prediction)
    assert result["status"] == "insufficient_data"
    assert result["recommendations"] == []

