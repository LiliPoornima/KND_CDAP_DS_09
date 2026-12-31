
from __future__ import annotations

import json
import shutil
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


# ============================================================
# Component 02 — Research Paper Results Collection
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "financial_inclusion" / "processed"
REPORT_DIR = ROOT / "outputs" / "financial_inclusion" / "reports"
PAPER_DIR = (
    REPORT_DIR
    / "paper_results_collection"
)

PAPER_DIR.mkdir(parents=True, exist_ok=True)

COPIED_DIR = PAPER_DIR / "source_outputs"
COPIED_DIR.mkdir(exist_ok=True)

SUMMARY_DIR = PAPER_DIR / "summary_tables"
SUMMARY_DIR.mkdir(exist_ok=True)

MANIFEST = []


# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def locate_file(filename: str) -> Path | None:
    """Find a named file under the project's outputs/data folders."""

    search_roots = [REPORT_DIR, DATA_DIR]

    for search_root in search_roots:
        if search_root.exists():
            matches = list(search_root.rglob(filename))

            if matches:
                return matches[0]

    return None


def copy_source_file(filename: str) -> Path | None:
    source = locate_file(filename)

    if source is None:
        print(f"[NOT FOUND] {filename}")
        MANIFEST.append({
            "filename": filename,
            "status": "NOT_FOUND",
            "source_path": None,
            "sha256": None,
        })
        return None

    destination = COPIED_DIR / filename
    shutil.copy2(source, destination)

    MANIFEST.append({
        "filename": filename,
        "status": "COPIED",
        "source_path": str(source.relative_to(ROOT)),
        "sha256": sha256_file(source),
    })

    print(f"[COPIED] {filename}")
    return destination


def load_json(filename: str) -> dict | None:
    path = locate_file(filename)

    if path is None:
        print(f"[JSON NOT FOUND] {filename}")
        return None

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data: dict, filename: str) -> None:
    path = SUMMARY_DIR / filename

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, default=str)

    print(f"[SAVED] {path.name}")


def save_dataframe(
    dataframe: pd.DataFrame,
    filename: str,
) -> None:
    path = SUMMARY_DIR / filename
    dataframe.to_csv(path, index=False)
    print(f"[SAVED] {path.name}")


# ------------------------------------------------------------
# 1. Collect original research result files
# ------------------------------------------------------------

SOURCE_FILES = [
    # Final K-Means selection and taxonomy
    "368_final_profile_selection_summary.json",
    "367_final_cluster_assignments.csv",

    # Supervised classification
    "376_supervised_classification_summary.json",

    # SHAP
    "390_shap_global_feature_importance.csv",
    "391_shap_profile_feature_importance.csv",
    "392_shap_profile_direction_analysis.csv",
    "393_shap_profile_interpretation.csv",
    "394_shap_individual_customer_explanations.csv",
    "396_shap_analysis_summary.json",
    "397_shap_validation_checks.csv",

    # Recommendation engine
    "405_recommendation_engine_summary.json",

    # Final modelling datasets
    "fi_component02_final_cohort.csv",
    "fi_component02_final_features.csv",
    "fi_component02_final_clustering_matrix.csv",
    "fi_component02_scenario_b_sensitivity.csv",
]

print("\n=== Collecting source result files ===")

for filename in SOURCE_FILES:
    copy_source_file(filename)


# ------------------------------------------------------------
# 2. Load the final modelling datasets
# ------------------------------------------------------------

features_path = (
    DATA_DIR / "fi_component02_final_features.csv"
)

matrix_path = (
    DATA_DIR / "fi_component02_final_clustering_matrix.csv"
)

cohort_path = (
    DATA_DIR / "fi_component02_final_cohort.csv"
)

features = (
    pd.read_csv(features_path)
    if features_path.exists()
    else None
)

matrix = (
    pd.read_csv(matrix_path)
    if matrix_path.exists()
    else None
)

cohort = (
    pd.read_csv(cohort_path)
    if cohort_path.exists()
    else None
)


# ------------------------------------------------------------
# 3. Dataset and sample information
# ------------------------------------------------------------

dataset_summary = {
    "collection_timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "project_root": str(ROOT),

    "raw_dataset": (
        "findex_microdata_2025_labelled_update112425.csv"
    ),

    "raw_dataset_rows": 144090,
    "raw_dataset_columns": 199,
    "raw_dataset_economies": 140,

    "final_cohort_rows": (
        int(len(cohort)) if cohort is not None else None
    ),

    "final_feature_rows": (
        int(len(features)) if features is not None else None
    ),

    "clustering_matrix_rows": (
        int(len(matrix)) if matrix is not None else None
    ),

    "clustering_matrix_columns": (
        int(len(matrix.columns)) if matrix is not None else None
    ),

    "final_feature_columns": (
        list(features.columns)
        if features is not None
        else []
    ),

    "clustering_matrix_columns_names": (
        list(matrix.columns)
        if matrix is not None
        else []
    ),
}

if features is not None:
    for candidate in [
        "economy",
        "economy_code",
        "economy_name",
    ]:
        if candidate in features.columns:
            dataset_summary["feature_economy_count"] = int(
                features[candidate].nunique()
            )
            dataset_summary["economy_column"] = candidate
            break

save_json(
    dataset_summary,
    "paper_dataset_summary.json",
)


# ------------------------------------------------------------
# 4. Dimension descriptive statistics
# ------------------------------------------------------------

DIMENSION_COLUMNS = [
    "connectivity__score",
    "financial_access__score",
    "digital_financial_usage__score",
    "digital_safety__score",
    "financial_resilience__score",
]

if matrix is not None:

    available_dimensions = [
        col for col in DIMENSION_COLUMNS
        if col in matrix.columns
    ]

    if available_dimensions:

        descriptive = matrix[
            available_dimensions
        ].describe().T.reset_index()

        descriptive = descriptive.rename(
            columns={"index": "dimension"}
        )

        descriptive["missing_count"] = (
            matrix[available_dimensions]
            .isna()
            .sum()
            .values
        )

        descriptive["missing_percent"] = (
            matrix[available_dimensions]
            .isna()
            .mean()
            .mul(100)
            .values
        )

        save_dataframe(
            descriptive,
            "paper_dimension_descriptive_statistics.csv",
        )

        # Correlation matrix
        correlation = matrix[
            available_dimensions
        ].corr()

        correlation.to_csv(
            SUMMARY_DIR
            / "paper_dimension_correlation_matrix.csv"
        )

        print(
            "[SAVED] paper_dimension_correlation_matrix.csv"
        )


# ------------------------------------------------------------
# 5. K-Means profile selection results
# ------------------------------------------------------------

kmeans_summary = load_json(
    "368_final_profile_selection_summary.json"
)

if kmeans_summary is not None:

    save_json(
        kmeans_summary,
        "paper_kmeans_selection_summary.json",
    )

    selected_results = {
        "stage": kmeans_summary.get("stage"),
        "status": kmeans_summary.get("status"),
        "algorithm": kmeans_summary.get("selected_algorithm"),
        "selected_k": kmeans_summary.get("selected_k"),
        "respondents": kmeans_summary.get("respondents"),
        "economies": kmeans_summary.get("economies"),
        "random_seed": kmeans_summary.get("random_seed"),
        "selection_basis": kmeans_summary.get("selection_basis"),
        "silhouette_limitation": kmeans_summary.get(
            "silhouette_limitation"
        ),
        "scenario_b": kmeans_summary.get("scenario_b"),
        "reproduction_ari": kmeans_summary.get(
            "stage2o_r_assignment_reproduction_ari"
        ),
    }

    save_json(
        selected_results,
        "paper_kmeans_key_results.json",
    )


# ------------------------------------------------------------
# 6. Supervised classifier results
# ------------------------------------------------------------

classifier_summary = load_json(
    "376_supervised_classification_summary.json"
)

if classifier_summary is not None:

    save_json(
        classifier_summary,
        "paper_supervised_classification_summary.json",
    )

    classifier_results = {
        "stage": classifier_summary.get("stage"),
        "respondents": classifier_summary.get("respondents"),
        "economies": classifier_summary.get("economies"),
        "selected_classifier": classifier_summary.get(
            "selected_classifier"
        ),
        "models_evaluated": classifier_summary.get(
            "models_evaluated"
        ),
        "cross_validation": classifier_summary.get(
            "cross_validation"
        ),
        "best_classifier_oof_metrics": classifier_summary.get(
            "best_classifier_oof_metrics"
        ),
        "target_interpretation": classifier_summary.get(
            "class_target_interpretation"
        ),
        "target_feature_overlap": classifier_summary.get(
            "target_feature_overlap"
        ),
    }

    save_json(
        classifier_results,
        "paper_classifier_key_results.json",
    )


# ------------------------------------------------------------
# 7. SHAP results
# ------------------------------------------------------------

shap_summary = load_json(
    "396_shap_analysis_summary.json"
)

if shap_summary is not None:

    save_json(
        shap_summary,
        "paper_shap_summary.json",
    )

    shap_results = {
        "stage": shap_summary.get("stage"),
        "background_sample_size": shap_summary.get(
            "background_sample_size"
        ),
        "explanation_sample_size": shap_summary.get(
            "explanation_sample_size"
        ),
        "max_additivity_error": shap_summary.get(
            "max_additivity_error_probability_scale"
        ),
        "profile_sample_counts": shap_summary.get(
            "profile_sample_counts_by_predicted_class"
        ),
        "interpretation_limits": shap_summary.get(
            "interpretation_limits"
        ),
    }

    save_json(
        shap_results,
        "paper_shap_key_results.json",
    )


# ------------------------------------------------------------
# 8. Recommendation-engine results
# ------------------------------------------------------------

recommendation_summary = load_json(
    "405_recommendation_engine_summary.json"
)

if recommendation_summary is not None:

    save_json(
        recommendation_summary,
        "paper_recommendation_summary.json",
    )

    recommendation_results = {
        "status": recommendation_summary.get("status"),
        "population_evaluated": recommendation_summary.get(
            "population_evaluated"
        ),
        "represented_economies": recommendation_summary.get(
            "represented_economies"
        ),
        "recommendations_generated": recommendation_summary.get(
            "recommendations_generated"
        ),
        "recommendations_by_profile": recommendation_summary.get(
            "recommendations_by_profile"
        ),
        "priority_method": recommendation_summary.get(
            "priority_method"
        ),
        "gap_definition": recommendation_summary.get(
            "gap_definition"
        ),
        "minimum_valid_items": recommendation_summary.get(
            "minimum_valid_items"
        ),
        "rule_counts": recommendation_summary.get(
            "rule_counts"
        ),
        "limitations": recommendation_summary.get(
            "limitations"
        ),
    }

    save_json(
        recommendation_results,
        "paper_recommendation_key_results.json",
    )


# ------------------------------------------------------------
# 9. Copy and summarize final implementation report
# ------------------------------------------------------------

implementation_report = locate_file(
    "final_implementation_report.md"
)

if implementation_report is not None:

    shutil.copy2(
        implementation_report,
        PAPER_DIR / "final_implementation_report.md",
    )

    print("[COPIED] final_implementation_report.md")


# ------------------------------------------------------------
# 10. Research artifact integrity manifest
# ------------------------------------------------------------

manifest_path = PAPER_DIR / "paper_source_manifest.csv"

pd.DataFrame(MANIFEST).to_csv(
    manifest_path,
    index=False,
)

print("[SAVED] paper_source_manifest.csv")


# ------------------------------------------------------------
# 11. Final collection status
# ------------------------------------------------------------

status = {
    "collection_status": "COMPLETED",
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "source_files_expected": len(SOURCE_FILES),

    "source_files_found": sum(
        item["status"] == "COPIED"
        for item in MANIFEST
    ),

    "source_files_missing": [
        item["filename"]
        for item in MANIFEST
        if item["status"] == "NOT_FOUND"
    ],

    "output_directory": str(PAPER_DIR),

    "important_note": (
        "Review all source files and verify each reported value "
        "against its original experiment output before publication."
    ),
}

save_json(
    status,
    "collection_status.json",
)

print("\n========================================")
print("COMPONENT 02 PAPER RESULTS COLLECTION")
print("========================================")
print(json.dumps(status, indent=2))
print("\nResults folder:")
print(PAPER_DIR)
