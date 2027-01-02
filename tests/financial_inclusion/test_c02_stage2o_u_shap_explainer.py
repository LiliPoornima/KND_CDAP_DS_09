from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "financial_inclusion"))

from c02_stage2o_u_shap_explainer import (  # noqa: E402
    FEATURES,
    ProfileSHAPExplainer,
    calculate_global_importance,
    calculate_profile_importance,
    explain_customer_profile,
    load_profile_shap_explainer,
)


@pytest.fixture(scope="module")
def fitted_explainer():
    bundle = joblib.load(ROOT / "models" / "financial_inclusion" / "component02_kmeans_profile_supervised_classifier_stage2ot.joblib")
    frame = pd.read_csv(ROOT / "data" / "financial_inclusion" / "processed" / "fi_component02_final_clustering_matrix.csv", usecols=FEATURES, nrows=12)
    return ProfileSHAPExplainer(bundle["model"], bundle, frame.to_numpy(), seed=42, nsamples=32)


@pytest.fixture(scope="module")
def score_row(fitted_explainer):
    return {feature: float(fitted_explainer.background[0, index]) for index, feature in enumerate(FEATURES)}


def test_model_loading(fitted_explainer):
    assert fitted_explainer.model is not None


def test_saved_explainer_and_background_loading():
    loaded = load_profile_shap_explainer()
    assert loaded.background.shape == (100, 5)


def test_feature_order(fitted_explainer):
    assert fitted_explainer.metadata["feature_columns"] == FEATURES


def test_class_order(fitted_explainer):
    assert fitted_explainer.class_ids.tolist() == [0, 1, 2, 3, 4]


def test_shap_output_shape(fitted_explainer):
    result = fitted_explainer.shap_values(fitted_explainer.background[:2])
    assert result.shape == (2, 5, 5)


def test_finite_shap_values(fitted_explainer):
    result = fitted_explainer.shap_values(fitted_explainer.background[:2])
    assert np.isfinite(result).all()


def test_reproducible_explanations(fitted_explainer):
    values = fitted_explainer.background[:2]
    first = fitted_explainer.shap_values(values, seed=42)
    second = fitted_explainer.shap_values(values, seed=42)
    assert np.allclose(first, second, atol=1e-10, rtol=0)


def test_global_importance_calculation():
    values = np.ones((3, 5, 5), dtype=float)
    result = calculate_global_importance(values)
    assert len(result) == 5
    assert result.mean_absolute_shap_probability.eq(1.0).all()
    assert result.relative_importance_percent.eq(20.0).all()


def test_profile_specific_importance_calculation(fitted_explainer):
    values = np.ones((10, 5, 5), dtype=float)
    predicted = np.repeat(np.arange(5), 2)
    metadata = fitted_explainer.metadata
    result = calculate_profile_importance(values, predicted, metadata)
    assert len(result) == 25
    assert result.groupby("cluster_id").predicted_profile_sample_count.first().eq(2).all()


def test_individual_customer_explanation(fitted_explainer, score_row):
    result = explain_customer_profile(score_row, fitted_explainer)
    assert result["profile_id"].startswith("C02-P")
    assert len(result["feature_shap_probability_contributions"]) == 5


def test_prediction_class_matches_explanation_class(fitted_explainer, score_row):
    result = explain_customer_profile(score_row, fitted_explainer)
    probabilities = np.array(list(result["class_probabilities"].values()))
    assert result["cluster_id"] == int(np.argmax(probabilities))


def test_explanation_can_target_the_assigned_kmeans_class(fitted_explainer, score_row):
    automatic = explain_customer_profile(score_row, fitted_explainer)
    assigned_class = (automatic["cluster_id"] + 1) % 5
    result = explain_customer_profile(score_row, fitted_explainer, class_id=assigned_class)
    assert result["cluster_id"] == assigned_class
    assert result["profile_id"] == fitted_explainer.metadata["profile_id_mapping"][str(assigned_class)]["profile_id"]


def test_invalid_input_dimensions_rejected(fitted_explainer):
    with pytest.raises(ValueError, match="exactly five"):
        fitted_explainer.shap_values(np.zeros((1, 4)))


def test_invalid_and_insufficient_customer_inputs_rejected(fitted_explainer):
    with pytest.raises(ValueError, match="exact saved order"):
        explain_customer_profile({"connectivity__score": 0.5}, fitted_explainer)
    bad = {feature: 0.5 for feature in FEATURES}
    bad[FEATURES[0]] = 1.2
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        explain_customer_profile(bad, fitted_explainer)
