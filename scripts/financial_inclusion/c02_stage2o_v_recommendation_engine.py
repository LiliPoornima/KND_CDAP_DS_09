"""Transparent, individual-gap-driven financial inclusion support suggestions."""

from functools import lru_cache
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOGUE = ROOT / "data" / "financial_inclusion" / "reference" / "component02_recommendation_catalogue.csv"
MODEL_METADATA = ROOT / "models" / "financial_inclusion" / "component02_kmeans_k5_stage2os_metadata.json"
TAXONOMY_FILE = ROOT / "outputs" / "financial_inclusion" / "reports" / "34_final_profile_taxonomy" / "361_final_profile_taxonomy.csv"
MIN_VALID_ITEMS = 2
FEATURES = [
    "connectivity__score", "financial_access__score", "digital_financial_usage__score",
    "digital_safety__score", "financial_resilience__score",
]
DIMENSION_KEYS = {
    "connectivity__score": "connectivity",
    "financial_access__score": "financial_access",
    "digital_financial_usage__score": "digital_financial_usage",
    "digital_safety__score": "digital_safety",
    "financial_resilience__score": "financial_resilience",
}
REQUIRED_CATALOGUE_COLUMNS = [
    "recommendation_id", "dimension", "dimension_score_column", "support_area",
    "recommendation_title", "recommendation_description", "suggested_bank_officer_action",
    "suggested_customer_guidance", "applicable_profiles", "profile_context", "trigger_condition",
    "evidence_source", "priority_method", "limitations", "requires_bank_validation",
]


@lru_cache(maxsize=1)
def _load_model_metadata():
    with open(MODEL_METADATA, "r", encoding="utf-8") as file:
        return json.load(file)


@lru_cache(maxsize=1)
def _load_taxonomy():
    frame = pd.read_csv(TAXONOMY_FILE)
    return {
        row.profile_id: {
            "profile_name": row.profile_name,
            "profile_description": row.profile_description,
            "suggested_support_areas": row.suggested_support_areas,
        }
        for row in frame.itertuples()
    }


def load_recommendation_catalogue(path=None):
    """Load and validate the editable CSV catalogue; returns serialisable rows."""
    source = Path(path) if path is not None else DEFAULT_CATALOGUE
    if not source.exists():
        raise FileNotFoundError(f"Recommendation catalogue not found: {source}")
    frame = pd.read_csv(source, keep_default_na=False)
    missing = [column for column in REQUIRED_CATALOGUE_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"Recommendation catalogue missing columns: {missing}")
    if frame["recommendation_id"].duplicated().any():
        raise ValueError("Recommendation IDs must be unique.")
    metadata = _load_model_metadata()
    known_profiles = {value["profile_id"] for value in metadata["profile_id_mapping"].values()}
    for row in frame.to_dict(orient="records"):
        if row["dimension_score_column"] not in FEATURES:
            raise ValueError(f"Unsupported dimension score column: {row['dimension_score_column']}")
        if not row["recommendation_id"].strip() or not row["recommendation_title"].strip():
            raise ValueError("Catalogue recommendation IDs and titles cannot be blank.")
        profiles = [part.strip() for part in row["applicable_profiles"].split("|")]
        if "ALL" not in profiles and not set(profiles).issubset(known_profiles):
            raise ValueError(f"Unknown profile ID in catalogue row {row['recommendation_id']}.")
        if not row["trigger_condition"].strip() or not row["priority_method"].strip():
            raise ValueError(f"Catalogue row {row['recommendation_id']} lacks a trigger or priority rule.")
    return frame.to_dict(orient="records")


def _resolve_profile(prediction_result):
    metadata = _load_model_metadata()
    mapping = metadata["profile_id_mapping"]
    cluster_id = prediction_result.get("cluster_id")
    profile_id = prediction_result.get("profile_id")
    profile_name = prediction_result.get("profile_name")
    if cluster_id is None and profile_id:
        matches = [int(key) for key, value in mapping.items() if value["profile_id"] == profile_id]
        if len(matches) == 1:
            cluster_id = matches[0]
    if cluster_id is None or str(cluster_id) not in mapping:
        return None
    expected = mapping[str(int(cluster_id))]
    if profile_id is not None and profile_id != expected["profile_id"]:
        raise ValueError("Prediction cluster ID and profile ID mapping disagree.")
    if profile_name is not None and profile_name != expected["profile_name"]:
        raise ValueError("Prediction profile name and saved model metadata disagree.")
    return {"cluster_id": int(cluster_id), **expected}


def calculate_individual_dimension_gaps(prediction_result, cohort_reference=None):
    """Compute individual score gaps, retaining signed and non-negative values."""
    if not isinstance(prediction_result, dict):
        raise TypeError("Prediction result must be a dictionary from the customer profile pipeline.")
    scores = prediction_result.get("dimension_scores")
    valid_counts = prediction_result.get("dimension_valid_item_counts", {})
    if not isinstance(scores, dict) or list(scores.keys()) != FEATURES:
        raise ValueError(f"Dimension scores must be present in exact feature order: {FEATURES}")
    if cohort_reference is None:
        cohort_reference = _load_model_metadata()["overall_dimension_means"]
    if list(cohort_reference.keys()) != FEATURES:
        raise ValueError("Cohort reference means must use the exact five-feature order.")
    results = []
    for feature in FEATURES:
        raw_score = scores[feature]
        count_key = feature
        count = valid_counts.get(count_key)
        reference = float(cohort_reference[feature])
        score = None if raw_score is None else float(raw_score)
        if score is not None and (not math.isfinite(score) or score < 0 or score > 1):
            raise ValueError(f"Invalid score for {feature}; expected a finite value in [0, 1].")
        if raw_score is None or count is None or int(count) < MIN_VALID_ITEMS:
            results.append({
                "dimension_score_column": feature, "dimension": DIMENSION_KEYS[feature],
                "score": score,
                "valid_item_count": None if count is None else int(count),
                "cohort_reference_mean": reference, "cohort_relative_gap": None,
                "nonnegative_shortfall": None, "assessment_status": "insufficient_data",
                "support_priority": "not_ranked_insufficient_data",
            })
            continue
        gap = reference - score
        shortfall = max(0.0, gap)
        results.append({
            "dimension_score_column": feature, "dimension": DIMENSION_KEYS[feature],
            "score": score, "valid_item_count": int(count),
            "cohort_reference_mean": reference, "cohort_relative_gap": gap,
            "nonnegative_shortfall": shortfall, "assessment_status": "scored",
            "support_priority": "pending_rank" if shortfall > 0 else "no_gap",
        })
    positive = sorted(
        [row for row in results if row["assessment_status"] == "scored" and row["nonnegative_shortfall"] > 0],
        key=lambda row: row["nonnegative_shortfall"], reverse=True,
    )
    distinct_values = sorted({row["nonnegative_shortfall"] for row in positive}, reverse=True)
    rank_lookup = {value: index + 1 for index, value in enumerate(distinct_values)}
    for row in positive:
        row["support_priority"] = f"relative_rank_{rank_lookup[row['nonnegative_shortfall']]}"
    return results


def identify_customer_support_areas(dimension_gaps, profile_id=None):
    """Identify only dimensions with valid, strictly positive individual gaps."""
    eligible = [
        row for row in dimension_gaps
        if row["assessment_status"] == "scored" and row["cohort_relative_gap"] > 0
    ]
    eligible.sort(key=lambda row: row["nonnegative_shortfall"], reverse=True)
    return [
        {"dimension": row["dimension"], "dimension_score_column": row["dimension_score_column"],
         "score": row["score"], "cohort_reference_mean": row["cohort_reference_mean"],
         "valid_item_count": row["valid_item_count"],
         "cohort_relative_gap": row["cohort_relative_gap"],
         "nonnegative_shortfall": row["nonnegative_shortfall"],
         "support_priority": row["support_priority"],
         "profile_context": profile_id}
        for row in eligible
    ]


def _model_explanation_context(shap_explanation, resolved_profile):
    if shap_explanation is None:
        return {
            "available": False,
            "description": "SHAP explanation was not supplied; recommendations use validated scores and gap rules only.",
            "top_influential_dimensions": [],
            "warning": "Model explanation unavailable; no recommendation was affected.",
        }
    if not isinstance(shap_explanation, dict):
        return {"available": False, "description": "SHAP payload has an unsupported format.", "top_influential_dimensions": [], "warning": "SHAP explanation ignored; gap rules remain unchanged."}
    if resolved_profile is None or shap_explanation.get("profile_id") != resolved_profile["profile_id"]:
        return {"available": False, "description": "SHAP profile does not match the K-Means prediction.", "top_influential_dimensions": [], "warning": "Mismatched SHAP explanation ignored; gap rules remain unchanged."}
    contributions = shap_explanation.get("feature_shap_probability_contributions", {})
    if list(contributions.keys()) != FEATURES:
        return {"available": False, "description": "SHAP contributions do not use the expected feature order.", "top_influential_dimensions": [], "warning": "Invalid SHAP explanation ignored; gap rules remain unchanged."}
    normalized = {feature: float(contributions[feature]) for feature in FEATURES}
    if not all(math.isfinite(value) for value in normalized.values()):
        return {"available": False, "description": "SHAP contributions contain non-finite values.", "top_influential_dimensions": [], "warning": "Invalid SHAP explanation ignored; gap rules remain unchanged."}
    ranking = sorted(FEATURES, key=lambda feature: abs(normalized[feature]), reverse=True)
    return {
        "available": True,
        "description": "SHAP contributions explain the supervised MLP's class-probability prediction, not causes or intervention effects.",
        "explained_profile_id": resolved_profile["profile_id"],
        "class_probabilities": shap_explanation.get("class_probabilities", {}),
        "feature_shap_probability_contributions": normalized,
        "top_influential_dimensions": [
            {"dimension": DIMENSION_KEYS[feature], "feature": feature,
             "shap_probability_contribution": normalized[feature]}
            for feature in ranking[:3]
        ],
        "warning": "SHAP is context only and did not trigger or prioritize recommendations.",
    }


def _catalogue_entry_for_dimension(rows, dimension_column, profile_id):
    candidates = [row for row in rows if row["dimension_score_column"] == dimension_column]
    contextual = [
        row for row in candidates
        if "ALL" not in [part.strip() for part in row["applicable_profiles"].split("|")]
        and profile_id in [part.strip() for part in row["applicable_profiles"].split("|")]
    ]
    generic = [row for row in candidates if "ALL" in [part.strip() for part in row["applicable_profiles"].split("|")]]
    selected = contextual[0] if contextual else (generic[0] if generic else None)
    return selected, bool(contextual)


def generate_customer_recommendations(prediction_result, shap_explanation=None, catalogue=None):
    """Return score-gap-driven support suggestions with optional SHAP context."""
    if not isinstance(prediction_result, dict):
        raise TypeError("prediction_result must be the output dictionary from predict_customer_profile.")
    status = prediction_result.get("status")
    if status not in {"success", "insufficient_dimension_data"}:
        raise ValueError(f"Unsupported customer scoring status: {status}")
    resolved_profile = _resolve_profile(prediction_result) if status == "success" else None
    if status == "success" and resolved_profile is None:
        raise ValueError("Successful prediction is missing a valid saved profile mapping.")
    dimension_gaps = calculate_individual_dimension_gaps(prediction_result)
    scored = [row for row in dimension_gaps if row["assessment_status"] == "scored"]
    if not scored:
        return {
            "status": "insufficient_data", "profile": None,
            "dimension_assessment": {row["dimension"]: row for row in dimension_gaps},
            "identified_support_areas": [], "recommendations": [],
            "model_explanation": _model_explanation_context(shap_explanation, None),
            "warnings": ["All five dimensions lack the required two valid scoring items; no gap-based recommendations were generated."],
            "limitations": _limitations(),
        }
    rows = load_recommendation_catalogue() if catalogue is None else _validate_catalogue_records(catalogue)
    support_areas = identify_customer_support_areas(dimension_gaps, resolved_profile["profile_id"] if resolved_profile else None)
    recommendations = []
    for area in support_areas:
        catalogue_row, contextual_match = _catalogue_entry_for_dimension(
            rows, area["dimension_score_column"], resolved_profile["profile_id"] if resolved_profile else None,
        )
        if catalogue_row is None:
            continue
        reason = (
            f"Individual {area['dimension']} score {area['score']:.4f} is below the represented-cohort mean "
            f"{area['cohort_reference_mean']:.4f} (relative gap {area['cohort_relative_gap']:.4f}); "
            f"at least {MIN_VALID_ITEMS} valid items were observed."
        )
        recommendations.append({
            "recommendation_id": catalogue_row["recommendation_id"],
            "dimension": catalogue_row["dimension"], "support_area": catalogue_row["support_area"],
            "recommendation_title": catalogue_row["recommendation_title"],
            "recommendation_description": catalogue_row["recommendation_description"],
            "suggested_bank_officer_action": catalogue_row["suggested_bank_officer_action"],
            "suggested_customer_guidance": catalogue_row["suggested_customer_guidance"],
            "evidence_type": "individual_cohort_relative_gap",
            "gap_evidence": {
                "score": area["score"], "cohort_reference_mean": area["cohort_reference_mean"],
                "cohort_relative_gap": area["cohort_relative_gap"],
                "nonnegative_shortfall": area["nonnegative_shortfall"],
                "valid_item_count": area["valid_item_count"],
            },
            "priority": area["support_priority"],
            "priority_method": catalogue_row["priority_method"],
            "profile_context_match": contextual_match,
            "profile_context": catalogue_row["profile_context"] if contextual_match else "Generic dimension support; profile-specific context was not used to override individual evidence.",
            "recommendation_reason": reason,
            "trigger_condition": catalogue_row["trigger_condition"],
            "limitations": catalogue_row["limitations"],
            "requires_bank_validation": str(catalogue_row["requires_bank_validation"]).lower() == "true",
        })
    model_context = _model_explanation_context(shap_explanation, resolved_profile)
    profile_context = None
    if resolved_profile is not None:
        taxonomy = _load_taxonomy().get(resolved_profile["profile_id"], {})
        profile_context = {
            "profile_id": resolved_profile["profile_id"], "profile_name": resolved_profile["profile_name"],
            "profile_description": taxonomy.get("profile_description", ""),
            "suggested_support_areas_reference": taxonomy.get("suggested_support_areas", ""),
            "context_only": True,
        }
    insufficient = [row["dimension"] for row in dimension_gaps if row["assessment_status"] == "insufficient_data"]
    result_status = "partial_assessment" if insufficient else "success"
    return {
        "status": result_status,
        "profile": profile_context,
        "dimension_assessment": {row["dimension"]: row for row in dimension_gaps},
        "identified_support_areas": support_areas,
        "recommendations": recommendations,
        "model_explanation": model_context,
        "warnings": ([f"Insufficient valid item data for: {', '.join(insufficient)}; no gap recommendation was generated for those dimensions."] if insufficient else []),
        "limitations": _limitations(),
    }


def generate_batch_recommendations(prediction_results, shap_explanations=None, catalogue=None):
    """Generate recommendations for a list of pipeline prediction results."""
    if not isinstance(prediction_results, list):
        raise TypeError("prediction_results must be a list of customer pipeline results.")
    explanations = shap_explanations if shap_explanations is not None else [None] * len(prediction_results)
    if len(explanations) != len(prediction_results):
        raise ValueError("shap_explanations length must match prediction_results.")
    return [
        generate_customer_recommendations(prediction, explanation, catalogue)
        for prediction, explanation in zip(prediction_results, explanations)
    ]


def _validate_catalogue_records(catalogue):
    if isinstance(catalogue, pd.DataFrame):
        catalogue = catalogue.to_dict(orient="records")
    if not isinstance(catalogue, list):
        raise TypeError("catalogue must be a list of row dictionaries or a DataFrame.")
    columns = set(REQUIRED_CATALOGUE_COLUMNS)
    if any(not isinstance(row, dict) or not columns.issubset(row) for row in catalogue):
        raise ValueError("Each catalogue row must contain the complete recommendation schema.")
    ids = [str(row["recommendation_id"]) for row in catalogue]
    if len(ids) != len(set(ids)):
        raise ValueError("Recommendation IDs must be unique.")
    return catalogue


def _limitations():
    return [
        "Profile labels are descriptive K-Means research categories; cohort-relative gaps are not official thresholds.",
        "Cohort-relative gaps compare with the represented 75-economy analysis cohort and are not validated operational benchmarks.",
        "Recommendations are transparent decision-support suggestions and have not been evaluated for intervention effectiveness.",
        "SHAP explains supervised MLP class-probability behaviour; it is not causal evidence and never triggers a recommendation.",
        "No loan approval, creditworthiness, default-risk, lending-eligibility, or product-suitability decision is made.",
        "Bank-specific product/service availability and all customer-facing materials require participating-bank validation.",
        "Missing or unasked responses remain missing and are not treated as negative answers.",
        "Assessment data require appropriate privacy and security controls before operational use.",
        "Real-world deployment requires stakeholder review and user testing.",
    ]
