"""Scenario A 19-response scoring and final K-Means customer profile inference.

The module consumes the approved coded/constructed response fields used in the
research data. It deliberately does not recreate upstream constructed-variable
logic for `internet_use` or `anydigpayment` from lower-level questionnaire items.
"""

from collections.abc import Mapping
from pathlib import Path
import json
import math

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "financial_inclusion" / "component02_kmeans_k5_stage2os.joblib"
FEATURE_ORDER = [
    "connectivity__score", "financial_access__score",
    "digital_financial_usage__score", "digital_safety__score",
    "financial_resilience__score",
]
INPUT_VARIABLES = [
    "con1", "internet_use", "con9", "con12", "account", "account_mob", "fin2",
    "anydigpayment", "pay_utilities", "receive_wages", "receive_transfers",
    "domestic_remittances", "con18", "con19", "con21", "con23", "saved",
    "fin24a", "fin24b",
]
SCORE_DIMENSIONS = {
    "connectivity__score": ["internet_use", "con9", "con12"],
    "financial_access__score": ["account", "account_mob", "fin2"],
    "digital_financial_usage__score": [
        "anydigpayment", "pay_utilities", "receive_wages", "receive_transfers", "domestic_remittances",
    ],
    "digital_safety__score": ["con18", "con19", "con21", "con23"],
    "financial_resilience__score": ["saved", "fin24a", "fin24b"],
}
MIN_VALID_ITEMS_BY_DIMENSION = {
    "connectivity__score": 2,
    "financial_access__score": 2,
    "digital_financial_usage__score": 2,
    "digital_safety__score": 2,
    "financial_resilience__score": 2,
}
# Legacy compatibility only.
# New scoring logic must use MIN_VALID_ITEMS_BY_DIMENSION.
MIN_VALID_ITEMS = 2
RESPONSE_DOMAINS = {
    "con1": {1, 2, 3, 4}, "internet_use": {0, 1}, "con9": {1, 2, 8, 9},
    "con12": {1, 2, 3, 4, 7, 8, 9}, "account": {0, 1}, "account_mob": {0, 1},
    "fin2": {1, 2, 3, 4}, "anydigpayment": {0, 1},
    "pay_utilities": {1, 2, 3, 4, 5}, "receive_wages": {1, 2, 3, 4, 5},
    "receive_transfers": {1, 2, 3, 4, 5}, "domestic_remittances": {1, 2, 3, 4},
    "con18": {1, 2, 8, 9}, "con19": {1, 2, 8, 9}, "con21": {1, 2, 8, 9},
    "con23": {1, 2, 8, 9}, "saved": {0, 1}, "fin24a": {1, 2, 3, 4, 5},
    "fin24b": {1, 2, 3, 4, 5, 6},
}
BASE_MAPS = {
    "internet_use": {0: 0.0, 1: 1.0}, "con9": {1: 1.0, 2: 0.0},
    "con12": {1: 1.0, 2: 0.75, 3: 0.50, 4: 0.25, 7: 0.0},
    "account": {0: 0.0, 1: 1.0}, "account_mob": {0: 0.0, 1: 1.0},
    "fin2": {1: 1.0, 2: 0.0}, "anydigpayment": {0: 0.0, 1: 1.0},
    "con18": {1: 1.0, 2: 0.0}, "con19": {1: 1.0, 2: 0.0},
    "con21": {1: 0.0, 2: 1.0}, "con23": {1: 0.0, 2: 1.0},
    "saved": {0: 0.0, 1: 1.0}, "fin24a": {1: 0.0, 2: 0.5, 3: 1.0},
    "fin24b": {1: 1.0, 2: 2 / 3, 3: 1 / 3, 4: 0.0},
}
TRANSACTION_MAPS = {
    "pay_utilities": {1: 1.0, 2: 0.0},
    "receive_wages": {1: 1.0, 2: 0.0},
    "receive_transfers": {1: 1.0, 2: 0.0},
    "domestic_remittances": {1: 1.0},
}


def _is_missing(value):
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def validate_customer_inputs(responses):
    """Validate the exact 19-key input contract and known codebook domains.

    None/NaN means unanswered, skipped, or not applicable. It is never recoded
    to zero. Every key must be present so a caller cannot silently omit fields.
    """
    if not isinstance(responses, Mapping):
        raise TypeError("Customer responses must be a mapping of variable names to coded values.")
    missing = [name for name in INPUT_VARIABLES if name not in responses]
    extra = [name for name in responses if name not in INPUT_VARIABLES]
    if missing:
        raise ValueError(f"Missing required input fields: {missing}")
    if extra:
        raise ValueError(f"Unexpected input fields: {extra}")
    normalized = {}
    for variable in INPUT_VARIABLES:
        value = responses[variable]
        if _is_missing(value):
            normalized[variable] = np.nan
            continue
        if isinstance(value, (bool, np.bool_)):
            value = int(value)
        if not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(float(value)):
            raise ValueError(f"{variable} must be a valid numeric response code or None.")
        integer = int(value)
        if float(integer) != float(value):
            raise ValueError(f"{variable} response code must be an integer.")
        if integer not in RESPONSE_DOMAINS[variable]:
            raise ValueError(f"Invalid response code {integer} for {variable}; expected one of {sorted(RESPONSE_DOMAINS[variable])} or None.")
        normalized[variable] = integer
    return normalized


def calculate_customer_dimension_scores(responses):
    """Apply Scenario A maps and dimension-specific valid-item minimums."""

    inputs = validate_customer_inputs(responses)

    mapped = {}

    for variable, mapping in BASE_MAPS.items():
        mapped[variable] = mapping.get(inputs[variable], np.nan)

    for variable, mapping in TRANSACTION_MAPS.items():
        mapped[variable] = mapping.get(inputs[variable], np.nan)

    scores = {}
    counts = {}

    for dimension, variables in SCORE_DIMENSIONS.items():

        values = [
            mapped.get(variable, np.nan)
            for variable in variables
        ]

        valid = [
            value for value in values
            if not _is_missing(value)
        ]

        minimum = MIN_VALID_ITEMS_BY_DIMENSION[dimension]

        counts[
            dimension.replace("__score", "__valid_items")
        ] = len(valid)

        scores[dimension] = (
            float(np.mean(valid))
            if len(valid) >= minimum
            else None
        )

    return {**scores, **counts}


def load_profile_model(model_path=None):
    path = Path(model_path) if model_path is not None else MODEL_PATH
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle or "metadata" not in bundle:
        raise ValueError(f"Unexpected K-Means artifact structure at {path}")
    metadata = bundle["metadata"]
    if metadata.get("feature_columns") != FEATURE_ORDER or metadata.get("cluster_count") != 5:
        raise ValueError("Saved K-Means model metadata does not match the five-score inference contract.")
    return bundle["model"], metadata


def predict_customer_profile(responses, model=None, metadata=None):
    """Score 19 coded/constructed responses and assign a final K-Means profile."""
    scores = calculate_customer_dimension_scores(responses)
    unavailable = [name for name in FEATURE_ORDER if scores[name] is None]
    base_result = {
        "dimension_scores": {name: scores[name] for name in FEATURE_ORDER},
        "dimension_valid_item_counts": {name: scores[name.replace("__score", "__valid_items")] for name in FEATURE_ORDER},
    }
    if unavailable:

        requirements = {
            dimension: MIN_VALID_ITEMS_BY_DIMENSION[dimension]
            for dimension in unavailable
        }

        return {
            "status": "insufficient_dimension_data",
            "error": (
                "Insufficient valid scoring items for the required "
                f"dimensions. Minimum requirements: {requirements}"
            ),
            **base_result,
        }
    if model is None or metadata is None:
        model, metadata = load_profile_model()
    if metadata.get("feature_columns") != FEATURE_ORDER:
        raise ValueError("K-Means feature order does not match the approved scoring output order.")
    mapping = metadata["profile_id_mapping"]
    # Import the established predictor, which checks ordered features and score bounds.
    try:
        from c02_stage2o_s_profile_predictor import predict_profile
    except ImportError:
        from scripts.financial_inclusion.c02_stage2o_s_profile_predictor import predict_profile
    prediction = predict_profile(model, metadata, {name: scores[name] for name in FEATURE_ORDER})
    profile = mapping[str(prediction["cluster_id"])]
    return {
        "status": "success", **base_result,
        "cluster_id": prediction["cluster_id"], "profile_id": profile["profile_id"],
        "profile_name": profile["profile_name"],
        "distance_to_assigned_centroid": prediction["distance_to_assigned_centroid"],
        "distances_to_all_centroids": prediction["distances_to_all_centroids"],
        "cohort_relative_dimension_gaps": prediction["profile_dimension_gap_summary"],
    }


def predict_customer_profiles_batch(responses_frame, model=None, metadata=None):
    """Predict a batch DataFrame with the exact required 19 response columns."""
    if list(responses_frame.columns) != INPUT_VARIABLES:
        raise ValueError(f"Batch columns must match the exact 19-variable order: {INPUT_VARIABLES}")
    if model is None or metadata is None:
        model, metadata = load_profile_model()
    records = [predict_customer_profile(row.to_dict(), model, metadata) for _, row in responses_frame.iterrows()]
    return pd.DataFrame(records, index=responses_frame.index)
