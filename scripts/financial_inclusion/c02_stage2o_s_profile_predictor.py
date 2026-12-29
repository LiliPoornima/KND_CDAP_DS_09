"""Validated inference helper for the Component 02 final profile model."""

from collections.abc import Mapping

import numpy as np


def predict_profile(model, metadata, scores, feature_names=None):
    """Assign one five-score record and return its profile and centroid distances.

    A mapping must be inserted in the exact saved feature order. A list/array
    must be accompanied by its feature_names so accidental reordering is caught.
    """
    expected = metadata["feature_columns"]
    if isinstance(scores, Mapping):
        supplied = list(scores.keys())
        if supplied != expected:
            raise ValueError(f"Feature order must be exactly: {expected}")
        values = [scores[name] for name in expected]
    else:
        if feature_names is None or list(feature_names) != expected:
            raise ValueError(f"Provide feature_names in exact saved order: {expected}")
        values = list(scores)
    if len(values) != len(expected):
        raise ValueError(f"Expected {len(expected)} dimension scores.")
    try:
        vector = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Dimension scores must be numeric.") from exc
    if vector.shape != (len(expected),) or not np.isfinite(vector).all():
        raise ValueError("Dimension scores must be finite and complete.")
    if ((vector < 0) | (vector > 1)).any():
        raise ValueError("Dimension scores must be within [0, 1].")

    cluster_id = int(model.predict(vector.reshape(1, -1))[0])
    centroids = np.asarray(model.cluster_centers_, dtype=float)
    distances = np.linalg.norm(centroids - vector, axis=1)
    profiles = metadata["profile_id_mapping"]
    profile = profiles[str(cluster_id)]
    profile_means = profile["dimension_means"]
    overall = metadata["overall_dimension_means"]
    gap_summary = {
        name: {
            "relative_gap_overall_minus_profile": float(overall[name] - profile_means[name]),
            "nonnegative_shortfall": float(max(overall[name] - profile_means[name], 0.0)),
        }
        for name in expected
    }
    return {
        "cluster_id": cluster_id,
        "profile_name": profile["profile_name"],
        "distance_to_assigned_centroid": float(distances[cluster_id]),
        "distances_to_all_centroids": {str(i): float(value) for i, value in enumerate(distances)},
        "profile_dimension_gap_summary": gap_summary,
    }
