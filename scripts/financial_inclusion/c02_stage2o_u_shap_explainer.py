"""Reusable probability-scale SHAP explanation for the saved Stage 2O-T MLP."""

from collections.abc import Mapping
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "financial_inclusion" / "component02_kmeans_profile_supervised_classifier_stage2ot.joblib"
ANALYSIS_DIR = ROOT / "outputs" / "financial_inclusion" / "reports" / "37_xai_shap_analysis"
BACKGROUND_PATH = ANALYSIS_DIR / "398_shap_background_sample.csv"
EXPLAINER_METADATA_PATH = ANALYSIS_DIR / "399_shap_explainer_metadata.json"
FEATURES = [
    "connectivity__score", "financial_access__score", "digital_financial_usage__score",
    "digital_safety__score", "financial_resilience__score",
]


def _validate_matrix(values):
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != len(FEATURES):
        raise ValueError(f"Expected a row or matrix with exactly five scores in order {FEATURES}.")
    if not np.isfinite(array).all():
        raise ValueError("SHAP inputs must be finite; missing scores are not supported.")
    if ((array < 0) | (array > 1)).any():
        raise ValueError("SHAP inputs must be within the approved [0, 1] score range.")
    return array


class ProfileSHAPExplainer:
    """Kernel SHAP over the saved MLP's class probability outputs."""

    def __init__(self, model, metadata, background, seed=42, nsamples=32):
        if metadata.get("feature_columns") != FEATURES:
            raise ValueError("Saved MLP feature order does not match the SHAP contract.")
        self.model = model
        self.metadata = metadata
        self.background = _validate_matrix(background)
        self.seed = int(seed)
        self.nsamples = int(nsamples)
        self.class_ids = np.asarray(model.classes_, dtype=int)
        if self.class_ids.tolist() != list(range(5)):
            raise ValueError(f"Unexpected MLP class order: {self.class_ids.tolist()}")
        self.explainer = shap.KernelExplainer(self.predict_proba, self.background)

    def predict_proba(self, values):
        matrix = _validate_matrix(values)
        probabilities = np.asarray(self.model.predict_proba(matrix), dtype=float)
        if probabilities.shape != (len(matrix), len(self.class_ids)):
            raise ValueError(f"Unexpected probability shape {probabilities.shape}.")
        if not np.isfinite(probabilities).all():
            raise ValueError("MLP returned non-finite class probabilities.")
        return probabilities

    def shap_values(self, values, seed=None):
        matrix = _validate_matrix(values)
        np.random.seed(self.seed if seed is None else int(seed))
        raw = self.explainer.shap_values(matrix, nsamples=self.nsamples, silent=True)
        array = np.asarray(raw, dtype=float)
        # SHAP 0.54 returns (rows, features, outputs); older versions may return a list.
        if isinstance(raw, list):
            array = np.stack([np.asarray(item, dtype=float) for item in raw], axis=-1)
        expected = (len(matrix), len(FEATURES), len(self.class_ids))
        if array.shape != expected:
            raise ValueError(f"Expected SHAP shape {expected}, got {array.shape}.")
        if not np.isfinite(array).all():
            raise ValueError("SHAP returned non-finite attributions.")
        return array


def calculate_global_importance(shap_values):
    values = np.asarray(shap_values, dtype=float)
    if values.ndim != 3 or values.shape[1:] != (5, 5) or not np.isfinite(values).all():
        raise ValueError("Global SHAP importance requires finite (rows, 5 features, 5 classes) values.")
    absolute = np.abs(values)
    means = absolute.mean(axis=(0, 2))
    deviations = absolute.mean(axis=2).std(axis=0, ddof=1) if len(values) > 1 else np.zeros(5)
    total = float(means.sum())
    ranking = np.argsort(-means)
    return pd.DataFrame([
        {"feature": feature, "mean_absolute_shap_probability": float(means[index]),
         "standard_deviation_absolute_shap": float(deviations[index]),
         "relative_importance_percent": float(means[index] / total * 100) if total else 0.0,
         "rank": int(np.where(ranking == index)[0][0] + 1)}
        for index, feature in enumerate(FEATURES)
    ]).sort_values("rank")


def load_profile_shap_explainer():
    """Load the saved MLP and deterministic background sample from Stage 2O-U."""
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or "model" not in bundle or "feature_columns" not in bundle:
        raise ValueError("Unexpected saved supervised model bundle.")
    if bundle["feature_columns"] != FEATURES or bundle.get("selected_model_name") != "MLP":
        raise ValueError("Saved artifact is not the selected MLP with expected feature order.")
    if not BACKGROUND_PATH.exists() or not EXPLAINER_METADATA_PATH.exists():
        raise FileNotFoundError("Run c02_stage2o_u_shap_analysis.py to create the SHAP background and metadata.")
    background_frame = pd.read_csv(BACKGROUND_PATH)
    if list(background_frame.columns) != FEATURES:
        raise ValueError("Saved SHAP background columns do not match feature order.")
    metadata = json.loads(EXPLAINER_METADATA_PATH.read_text(encoding="utf-8"))
    return ProfileSHAPExplainer(
        bundle["model"], bundle, background_frame.to_numpy(dtype=float),
        seed=metadata["random_seed"], nsamples=metadata["kernel_nsamples"],
    )


def explain_customer_profile(
    customer: Mapping,
    explainer: ProfileSHAPExplainer | None = None,
    class_id: int | None = None,
) -> dict:
    """Explain one five-score input or the score object from the customer pipeline.

    `customer` may be an ordered score mapping or a customer-pipeline result with
    a `dimension_scores` mapping. Returned SHAP values explain class probabilities.
    """
    if not isinstance(customer, Mapping):
        raise TypeError("Customer explanation input must be a score mapping.")
    scores = customer.get("dimension_scores", customer)
    if list(scores.keys()) != FEATURES:
        raise ValueError(f"Dimension score keys must match the exact saved order: {FEATURES}")
    vector = _validate_matrix([scores[name] for name in FEATURES])
    if explainer is None:
        explainer = load_profile_shap_explainer()
    probabilities = explainer.predict_proba(vector)[0]
    values = explainer.shap_values(vector)[0]
    target_class_id = class_id is not None
    if class_id is None:
        class_id = int(explainer.class_ids[int(np.argmax(probabilities))])
    elif int(class_id) not in explainer.class_ids:
        raise ValueError(f"Requested class_id {class_id} is not present in the saved explainer.")
    class_id = int(class_id)
    class_position = int(np.where(explainer.class_ids == class_id)[0][0])
    contributions = values[:, class_position]
    mapping = explainer.metadata["profile_id_mapping"][str(class_id)]
    order = np.argsort(contributions)
    negative = [
        {"feature": FEATURES[index], "shap_probability_contribution": float(contributions[index])}
        for index in order[:min(3, len(order))] if contributions[index] < 0
    ]
    positive = [
        {"feature": FEATURES[index], "shap_probability_contribution": float(contributions[index])}
        for index in order[::-1][:min(3, len(order))] if contributions[index] > 0
    ]
    top_positive = positive[0] if positive else None
    top_negative = negative[0] if negative else None
    explanation = (
        f"The supervised MLP assigns probability {probabilities[class_position]:.3f} "
        f"to {mapping['profile_id']} ({mapping['profile_name']})."
    )
    if top_positive:
        explanation += f" {top_positive['feature']} contributes {top_positive['shap_probability_contribution']:+.3f} toward this class probability."
    if top_negative:
        explanation += f" {top_negative['feature']} contributes {top_negative['shap_probability_contribution']:+.3f} away from this class probability."
    return {
        "cluster_id": class_id, "profile_id": mapping["profile_id"],
        "profile_name": mapping["profile_name"],
        "class_probabilities": {str(int(cls)): float(probabilities[pos]) for pos, cls in enumerate(explainer.class_ids)},
        "feature_shap_probability_contributions": {
            feature: float(contributions[index]) for index, feature in enumerate(FEATURES)
        },
        "top_positive_contributions": positive,
        "top_negative_contributions": negative,
        "explanation": explanation,
        "explanation_scale": "class probability; positive SHAP adds to the explained class probability relative to the background expectation",
        "explained_class_source": "kmeans_assigned_profile" if target_class_id else "surrogate_highest_probability",
    }


def calculate_profile_importance(shap_values, predicted_classes, metadata):
    values = np.asarray(shap_values, dtype=float)
    predicted = np.asarray(predicted_classes, dtype=int)
    if values.ndim != 3 or values.shape != (len(predicted), 5, 5):
        raise ValueError("Profile importance requires aligned (rows, 5, 5) SHAP values and predicted classes.")
    if not np.isfinite(values).all() or not set(np.unique(predicted)).issubset(set(range(5))):
        raise ValueError("Profile importance received invalid SHAP values or classes.")
    rows = []
    for class_id in range(5):
        selected = values[predicted == class_id, :, class_id]
        if len(selected) == 0:
            raise ValueError(f"No predicted examples for profile class {class_id}.")
        means = np.abs(selected).mean(axis=0)
        total = float(means.sum())
        ranking = np.argsort(-means)
        profile = metadata["profile_id_mapping"][str(class_id)]
        for index, feature in enumerate(FEATURES):
            rows.append({
                "cluster_id": class_id, "profile_id": profile["profile_id"],
                "profile_name": profile["profile_name"],
                "predicted_profile_sample_count": int(len(selected)),
                "feature": feature, "mean_absolute_shap_probability": float(means[index]),
                "relative_importance_percent": float(means[index] / total * 100) if total else 0.0,
                "importance_rank": int(np.where(ranking == index)[0][0] + 1),
            })
    return pd.DataFrame(rows)
