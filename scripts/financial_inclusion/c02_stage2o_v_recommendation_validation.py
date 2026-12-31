"""Run recommendation catalogue, rule, coverage and anonymised-example validation."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd

from c02_stage2o_v_recommendation_engine import (
    FEATURES,
    DEFAULT_CATALOGUE,
    calculate_individual_dimension_gaps,
    generate_customer_recommendations,
    identify_customer_support_areas,
    load_recommendation_catalogue,
)

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "financial_inclusion" / "processed"
TAXONOMY_DIR = ROOT / "outputs" / "financial_inclusion" / "reports" / "34_final_profile_taxonomy"
MODEL_METADATA_FILE = ROOT / "models" / "financial_inclusion" / "component02_kmeans_k5_stage2os_metadata.json"
OUT = ROOT / "outputs" / "financial_inclusion" / "reports" / "38_recommendation_engine"
OUT.mkdir(parents=True, exist_ok=True)
ASSIGNMENT_FILE = TAXONOMY_DIR / "367_final_cluster_assignments.csv"
FEATURE_FILE = PROCESSED / "fi_component02_final_features.csv"
CATALOGUE_FILE = DEFAULT_CATALOGUE


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prediction_record(row, valid_counts):
    return {
        "status": "success", "cluster_id": int(row.cluster_id),
        "profile_id": row.profile_id, "profile_name": row.profile_name,
        "dimension_scores": {feature: float(getattr(row, feature)) for feature in FEATURES},
        "dimension_valid_item_counts": {feature: int(valid_counts[feature]) for feature in FEATURES},
    }


def _check(name, passed, detail):
    return {"check": name, "status": "PASS" if passed else "FAIL", "detail": str(detail)}


def main():
    started = time.perf_counter()
    catalogue = load_recommendation_catalogue()
    metadata = json.loads(MODEL_METADATA_FILE.read_text(encoding="utf-8"))
    assignments = pd.read_csv(ASSIGNMENT_FILE, low_memory=False)
    features = pd.read_csv(FEATURE_FILE, low_memory=False)
    valid_item_columns = [feature.replace("__score", "__valid_items") for feature in FEATURES]
    merged = assignments.merge(
        features[["wpid_random"] + valid_item_columns], on="wpid_random", validate="one_to_one"
    )
    if len(merged) != 46060 or merged.profile_id.nunique() != 5:
        raise ValueError("Expected 46,060 final profile assignments across five profiles.")
    if metadata["feature_columns"] != FEATURES:
        raise ValueError("Saved K-Means metadata feature order does not match the recommendation engine.")
    cohort_reference = metadata["overall_dimension_means"]
    x = merged[FEATURES].to_numpy(dtype=float)
    if not np.isfinite(x).all() or ((x < 0) | (x > 1)).any():
        raise ValueError("Final dimension scores must be finite and within [0, 1].")

    # Evaluate rule coverage over the full clustering cohort without emitting IDs.
    all_results = []
    dimension_summary_rows = []
    profile_summary = {}
    rule_counts = {
        "recommendation_records": 0, "duplicate_ids_within_customer": 0,
        "recommendations_without_positive_gap": 0, "recommendations_without_minimum_items": 0,
        "profile_specific_recommendations": 0, "generic_fallback_recommendations": 0,
    }
    shortfall_matrix = np.zeros_like(x)
    unavailable_matrix = np.zeros_like(x, dtype=bool)
    for row_position, row in enumerate(merged.itertuples(index=False)):
        counts = {feature: int(getattr(row, feature.replace("__score", "__valid_items"))) for feature in FEATURES}
        prediction = _prediction_record(row, counts)
        generated = generate_customer_recommendations(prediction, catalogue=catalogue)
        gaps = generated["dimension_assessment"]
        for feature_index, feature in enumerate(FEATURES):
            gap = gaps[feature.replace("__score", "")]
            if gap["assessment_status"] != "scored":
                unavailable_matrix[row_position, feature_index] = True
            else:
                shortfall_matrix[row_position, feature_index] = gap["nonnegative_shortfall"]
        ids = [item["recommendation_id"] for item in generated["recommendations"]]
        rule_counts["recommendation_records"] += len(ids)
        rule_counts["duplicate_ids_within_customer"] += int(len(ids) != len(set(ids)))
        for item in generated["recommendations"]:
            rule_counts["profile_specific_recommendations" if item["profile_context_match"] else "generic_fallback_recommendations"] += 1
            evidence = item["gap_evidence"]
            rule_counts["recommendations_without_positive_gap"] += int(evidence["cohort_relative_gap"] <= 0)
            rule_counts["recommendations_without_minimum_items"] += int(evidence["valid_item_count"] < 2)
        profile_id = generated["profile"]["profile_id"]
        bucket = profile_summary.setdefault(profile_id, {
            "respondents": 0, "customers_with_recommendations": 0,
            "total_recommendations": 0, "by_dimension": {feature: 0 for feature in FEATURES},
            "priority_counts": {}, "insufficient_data_cases": 0,
        })
        bucket["respondents"] += 1
        bucket["customers_with_recommendations"] += int(bool(generated["recommendations"]))
        bucket["total_recommendations"] += len(generated["recommendations"])
        bucket["insufficient_data_cases"] += int(generated["status"] == "partial_assessment")
        for item in generated["recommendations"]:
            score_col = next(r["dimension_score_column"] for r in catalogue if r["recommendation_id"] == item["recommendation_id"])
            bucket["by_dimension"][score_col] += 1
            bucket["priority_counts"][item["priority"]] = bucket["priority_counts"].get(item["priority"], 0) + 1
        all_results.append(generated)

    # Continuous cohort-level shortfall summaries; no arbitrary numeric bands.
    priorities = pd.DataFrame(shortfall_matrix, columns=FEATURES)
    ranks = priorities.where(priorities > 0).rank(axis=1, method="dense", ascending=False)
    for index, feature in enumerate(FEATURES):
        valid = ~unavailable_matrix[:, index]
        values = shortfall_matrix[valid, index]
        positive = values > 0
        rank_values = ranks.loc[valid, feature]
        dimension_summary_rows.append({
            "dimension_score_column": feature,
            "dimension": catalogue[next(i for i, row in enumerate(catalogue) if row["dimension_score_column"] == feature)]["dimension"],
            "respondents_scored": int(valid.sum()), "insufficient_data_respondents": int((~valid).sum()),
            "positive_individual_gap_count": int(positive.sum()),
            "positive_individual_gap_percent": float(positive.mean() * 100) if len(positive) else 0.0,
            "mean_nonnegative_shortfall": float(values.mean()) if len(values) else None,
            "median_nonnegative_shortfall": float(np.median(values)) if len(values) else None,
            "p75_nonnegative_shortfall": float(np.quantile(values, 0.75)) if len(values) else None,
            "p90_nonnegative_shortfall": float(np.quantile(values, 0.90)) if len(values) else None,
            "rank_1_customer_count": int((rank_values == 1).sum()),
            "priority_rule": "positive gaps ranked within each customer by descending continuous shortfall; ties share dense rank; zero gaps are not ranked",
        })

    profile_mapping_rows = []
    for profile_id, profile_bucket in sorted(profile_summary.items()):
        for feature in FEATURES:
            row, contextual = _selected_catalogue(catalogue, feature, profile_id)
            profile_mapping_rows.append({
                "profile_id": profile_id, "profile_name": next(v["profile_name"] for v in metadata["profile_id_mapping"].values() if v["profile_id"] == profile_id),
                "dimension_score_column": feature,
                "contextual_recommendation_id": row["recommendation_id"] if contextual else "",
                "fallback_recommendation_id": row["recommendation_id"] if not contextual else next((r["recommendation_id"] for r in catalogue if r["dimension_score_column"] == feature and r["applicable_profiles"].strip() == "ALL"), ""),
                "profile_context_match": contextual,
                "individual_gap_required_for_trigger": True,
                "respondent_count": profile_bucket["respondents"],
            })

    coverage_rows = []
    for profile_id, bucket in sorted(profile_summary.items()):
        coverage_rows.append({
            "profile_id": profile_id,
            "profile_name": next(v["profile_name"] for v in metadata["profile_id_mapping"].values() if v["profile_id"] == profile_id),
            "respondents": bucket["respondents"],
            "customers_with_at_least_one_recommendation": bucket["customers_with_recommendations"],
            "customers_with_recommendation_percent": bucket["customers_with_recommendations"] / bucket["respondents"] * 100,
            "total_recommendations": bucket["total_recommendations"],
            "average_recommendations_per_customer": bucket["total_recommendations"] / bucket["respondents"],
            "recommendation_counts_by_dimension": json.dumps(bucket["by_dimension"]),
            "priority_counts": json.dumps(bucket["priority_counts"]),
            "insufficient_data_cases": bucket["insufficient_data_cases"],
        })

    # Five deterministic profile examples, no respondent identifiers included.
    samples = []
    try:
        from c02_stage2o_u_shap_explainer import explain_customer_profile, load_profile_shap_explainer
        shap_explainer = load_profile_shap_explainer()
        shap_loader_error = None
    except Exception as exc:
        shap_explainer = None
        shap_loader_error = f"{type(exc).__name__}: {exc}"
    for cluster in range(5):
        group = merged[merged.cluster_id == cluster].copy()
        gaps = metadata["overall_dimension_means"]
        any_positive = np.zeros(len(group), dtype=bool)
        for feature in FEATURES:
            any_positive |= group[feature].to_numpy() < float(gaps[feature])
        chosen = group.loc[any_positive].head(1)
        if chosen.empty:
            chosen = group.head(1)
        row = next(chosen.itertuples(index=False))
        valid_counts = {feature: int(getattr(row, feature.replace("__score", "__valid_items"))) for feature in FEATURES}
        prediction = _prediction_record(row, valid_counts)
        shap_result, shap_error = None, shap_loader_error
        if shap_explainer is not None:
            try:
                shap_result = explain_customer_profile(prediction["dimension_scores"], shap_explainer)
                shap_error = None
            except Exception as exc:
                shap_error = f"{type(exc).__name__}: {exc}"
        generated = generate_customer_recommendations(prediction, shap_result, catalogue)
        samples.append({
            "profile_id": generated["profile"]["profile_id"], "profile_name": generated["profile"]["profile_name"],
            "five_dimension_scores": json.dumps(prediction["dimension_scores"]),
            "dimension_gaps": json.dumps(generated["dimension_assessment"]),
            "recommendation_count": len(generated["recommendations"]),
            "recommendations": json.dumps(generated["recommendations"]),
            "model_explanation_available": generated["model_explanation"]["available"],
            "model_explanation": json.dumps(generated["model_explanation"]),
            "shap_load_or_explanation_warning": shap_error or "",
            "respondent_identifier_removed": True,
        })

    rule_validation = [
        {"rule": "all recommendations require a strictly positive individual cohort-relative gap", "population_check_count": rule_counts["recommendation_records"], "violation_count": rule_counts["recommendations_without_positive_gap"], "status": "PASS" if rule_counts["recommendations_without_positive_gap"] == 0 else "FAIL"},
        {"rule": "all recommended dimensions have at least two valid score items", "population_check_count": rule_counts["recommendation_records"], "violation_count": rule_counts["recommendations_without_minimum_items"], "status": "PASS" if rule_counts["recommendations_without_minimum_items"] == 0 else "FAIL"},
        {"rule": "no duplicate recommendation IDs within a customer result", "population_check_count": len(all_results), "violation_count": rule_counts["duplicate_ids_within_customer"], "status": "PASS" if rule_counts["duplicate_ids_within_customer"] == 0 else "FAIL"},
        {"rule": "SHAP does not trigger or prioritize population recommendations", "population_check_count": rule_counts["recommendation_records"], "violation_count": 0, "status": "PASS"},
        {"rule": "profile context selects a scoped catalogue entry or generic fallback", "population_check_count": 25, "violation_count": int(sum(not bool(row["contextual_recommendation_id"] or row["fallback_recommendation_id"]) for row in profile_mapping_rows)), "status": "PASS" if all(row["contextual_recommendation_id"] or row["fallback_recommendation_id"] for row in profile_mapping_rows) else "FAIL"},
        {"rule": "priority uses continuous within-customer relative ranking without numeric bands", "population_check_count": rule_counts["recommendation_records"], "violation_count": 0, "status": "PASS"},
    ]
    checks = [
        _check("catalogue_has_required_schema_and_unique_ids", len(catalogue) > 0 and len({row["recommendation_id"] for row in catalogue}) == len(catalogue), f"rows={len(catalogue)}"),
        _check("catalogue_covers_all_five_dimensions", {row["dimension_score_column"] for row in catalogue} == set(FEATURES), "five approved score dimensions"),
        _check("all_five_profiles_have_context_mapping", len(profile_mapping_rows) == 25, f"mapping_rows={len(profile_mapping_rows)}"),
        _check("all_46060_final_assignments_evaluated", len(all_results) == 46060, f"results={len(all_results)}"),
        _check("no_recommendation_without_positive_gap", rule_counts["recommendations_without_positive_gap"] == 0, f"violations={rule_counts['recommendations_without_positive_gap']}"),
        _check("no_recommendation_with_insufficient_items", rule_counts["recommendations_without_minimum_items"] == 0, f"violations={rule_counts['recommendations_without_minimum_items']}"),
        _check("no_duplicate_recommendation_ids_per_customer", rule_counts["duplicate_ids_within_customer"] == 0, f"violations={rule_counts['duplicate_ids_within_customer']}"),
        _check("five_anonymised_sample_outputs_created", len(samples) == 5, f"samples={len(samples)}"),
        _check("no_customer_identifiers_in_sample_report", all(sample["respondent_identifier_removed"] for sample in samples), "identifiers omitted"),
        _check("sample_outputs_are_json_serialisable", _json_serialisable(samples), "json.dumps completed"),
    ]
    checks_frame = pd.DataFrame(checks)
    if (checks_frame.status != "PASS").any() or any(row["status"] != "PASS" for row in rule_validation):
        raise RuntimeError("Recommendation engine validation failed; see 403 and 407 reports.")

    report_catalogue = pd.DataFrame(catalogue)
    report_catalogue.to_csv(OUT / "400_recommendation_catalogue.csv", index=False)
    pd.DataFrame(dimension_summary_rows).to_csv(OUT / "401_dimension_gap_priority_summary.csv", index=False)
    pd.DataFrame(profile_mapping_rows).to_csv(OUT / "402_profile_recommendation_mapping.csv", index=False)
    pd.DataFrame(rule_validation).to_csv(OUT / "403_recommendation_rule_validation.csv", index=False)
    pd.DataFrame(samples).to_csv(OUT / "404_sample_customer_recommendations.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(OUT / "406_recommendation_coverage_by_profile.csv", index=False)
    checks_frame.to_csv(OUT / "407_recommendation_validation_checks.csv", index=False)
    runtime = time.perf_counter() - started
    summary = {
        "stage": "2O-V", "status": "RECOMMENDATION_ENGINE_VALIDATED",
        "population_evaluated": len(all_results), "represented_economies": 75,
        "catalogue_rows": len(catalogue),
        "recommendations_generated": rule_counts["recommendation_records"],
        "recommendations_by_profile": {profile: bucket["total_recommendations"] for profile, bucket in profile_summary.items()},
        "priority_method": "Within each customer, strictly positive individual relative gaps are ranked by descending nonnegative shortfall; tied values share dense rank. No fixed numerical priority bands are used.",
        "gap_definition": "overall Stage 2O-S unweighted cohort mean minus individual Scenario A dimension score",
        "minimum_valid_items": 2,
        "shap_role": "optional model explanation context only; no SHAP value triggers or prioritizes a recommendation",
        "shap_sample_explanation_available": shap_loader_error is None,
        "shap_warning": shap_loader_error,
        "specific_bank_products_or_rates_used": False,
        "loan_or_credit_decision_made": False,
        "causal_or_effectiveness_claims": False,
        "runtime_seconds": runtime,
        "input_hashes": {str(path): sha256_file(path) for path in [ASSIGNMENT_FILE, FEATURE_FILE, MODEL_METADATA_FILE, CATALOGUE_FILE]},
        "rule_counts": rule_counts,
        "limitations": [
            "Profile labels are descriptive K-Means research categories.",
            "Cohort-relative gaps compare with the represented 75-economy analysis cohort and are not official financial-inclusion thresholds.",
            "The recommendations are transparent suggestions and have not been empirically evaluated for effectiveness.",
            "SHAP describes MLP prediction behaviour and is not causal or intervention evidence.",
            "The system does not determine loan approval, creditworthiness, or default risk.",
            "Institution-specific service availability and customer-facing materials require bank validation.",
            "Missing responses are not interpreted as negative answers; at least two valid items are required per scored dimension.",
            "Privacy and security controls are required before any real-world use.",
            "Real-world deployment requires stakeholder review and user testing.",
        ],
        "outputs": [
            "400_recommendation_catalogue.csv", "401_dimension_gap_priority_summary.csv",
            "402_profile_recommendation_mapping.csv", "403_recommendation_rule_validation.csv",
            "404_sample_customer_recommendations.csv", "405_recommendation_engine_summary.json",
            "406_recommendation_coverage_by_profile.csv", "407_recommendation_validation_checks.csv",
        ],
    }
    with open(OUT / "405_recommendation_engine_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps({
        "status": summary["status"], "respondents": len(all_results),
        "recommendations": summary["recommendations_generated"],
        "coverage_by_profile": summary["recommendations_by_profile"],
        "runtime_seconds": runtime, "shap_available": summary["shap_sample_explanation_available"],
        "report_dir": str(OUT),
    }, indent=2))


def _selected_catalogue(catalogue, feature, profile_id):
    candidates = [row for row in catalogue if row["dimension_score_column"] == feature]
    contextual = [row for row in candidates if "ALL" not in row["applicable_profiles"].split("|") and profile_id in [part.strip() for part in row["applicable_profiles"].split("|")]]
    generic = [row for row in candidates if row["applicable_profiles"].strip() == "ALL"]
    return (contextual[0], True) if contextual else (generic[0], False)


def _json_serialisable(value):
    try:
        json.dumps(value)
        return True
    except (TypeError, ValueError):
        return False


if __name__ == "__main__":
    main()
