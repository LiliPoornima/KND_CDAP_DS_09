"""Finalize Component 02 k=5 profile taxonomy and inference artifact."""

from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "financial_inclusion" / "processed"
REPORT_DIR = ROOT / "outputs" / "financial_inclusion" / "reports" / "34_final_profile_taxonomy"
MODEL_DIR = ROOT / "models" / "financial_inclusion"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MATRIX_FILE = PROCESSED / "fi_component02_final_clustering_matrix.csv"
FEATURE_FILE = PROCESSED / "fi_component02_final_features.csv"
SCENARIO_B_FILE = PROCESSED / "fi_component02_scenario_b_sensitivity.csv"
ADVANCED_DIR = ROOT / "outputs" / "financial_inclusion" / "reports" / "33_advanced_profile_validation"
SCORING_SCRIPT = ROOT / "scripts" / "financial_inclusion" / "c02_stage2o_z_final_feature_dataset.py"
MODEL_FILE = MODEL_DIR / "component02_kmeans_k5_stage2os.joblib"
MODEL_METADATA_FILE = MODEL_DIR / "component02_kmeans_k5_stage2os_metadata.json"

ID_COL, ECONOMY_COL, WEIGHT_COL = "wpid_random", "economy", "wgt"
FEATURES = [
    "connectivity__score", "financial_access__score",
    "digital_financial_usage__score", "digital_safety__score",
    "financial_resilience__score",
]
DIMENSIONS = {
    "connectivity__score": "Digital connectivity",
    "financial_access__score": "Financial access",
    "digital_financial_usage__score": "Digital financial usage",
    "digital_safety__score": "Digital safety",
    "financial_resilience__score": "Financial resilience",
}
SEED, K = 42, 5
PROFILE_NAMES = {
    0: "Broadly Strong Multidimensional Inclusion",
    1: "Digitally Connected but Financially Underserved",
    2: "Connectivity-Constrained but Financially Active",
    3: "Connectivity and Financial Activity Constrained",
    4: "Digitally Active but Financially Resilience-Constrained",
}
PROFILE_DESCRIPTIONS = {
    0: "High mean scores across all five dimensions; relative resilience is lower than the other dimensions but remains the group's strongest broad profile.",
    1: "Very strong connectivity and digital safety alongside the cohort's largest financial access and digital financial usage gaps.",
    2: "High financial access and digital financial usage despite substantially lower connectivity and below-cohort digital safety.",
    3: "Simultaneous constraints in connectivity, financial access, and digital financial usage, with comparatively stronger digital safety and resilience.",
    4: "High connectivity, access, usage, and safety, paired with the group's distinctly lower financial resilience.",
}
SUPPORT_AREAS = {
    0: "Maintain broad access and usage; consider voluntary resilience-building, savings, and shock-preparedness support.",
    1: "Explore accessible account opening, account activation, and practical digital-payment onboarding matched to local availability.",
    2: "Explore reliable connectivity access, affordable data/device support, and safe digital service access while recognizing existing financial activity.",
    3: "Consider coordinated foundational connectivity and account/usage support, with low-complexity assisted and offline pathways.",
    4: "Explore savings continuity, emergency liquidity information, and resilience-building support while preserving strong digital access and use.",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_inputs():
    matrix = pd.read_csv(MATRIX_FILE, low_memory=False)
    required = [ID_COL, ECONOMY_COL] + FEATURES
    missing = sorted(set(required) - set(matrix.columns))
    if missing:
        raise ValueError(f"Clustering matrix is missing columns: {missing}")
    if matrix[ID_COL].isna().any() or matrix[ID_COL].duplicated().any() or matrix[ECONOMY_COL].isna().any():
        raise ValueError("Respondent IDs must be unique and economy values present.")
    values = matrix[FEATURES].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any() or not np.isfinite(values.to_numpy()).all():
        raise ValueError("Dimension scores must be complete and finite; no imputation is performed.")
    if ((values < 0) | (values > 1)).any().any():
        raise ValueError("Dimension scores must be within [0, 1].")
    matrix[FEATURES] = values
    features = pd.read_csv(FEATURE_FILE, usecols=[ID_COL, WEIGHT_COL], low_memory=False)
    if features[ID_COL].isna().any() or features[ID_COL].duplicated().any():
        raise ValueError("Feature dataset respondent IDs must be unique and present.")
    if ((features[WEIGHT_COL] <= 0) | ~np.isfinite(features[WEIGHT_COL])).any():
        raise ValueError("Survey weights must be finite and positive for descriptive estimates.")
    weighted = matrix[[ID_COL]].merge(features[[ID_COL, WEIGHT_COL]], on=ID_COL, how="left", validate="one_to_one")
    if weighted[WEIGHT_COL].isna().any():
        raise ValueError("Survey weights are missing for clustering respondents.")
    return matrix, weighted


def fit_stable_model(x, reference_labels):
    model = KMeans(n_clusters=K, random_state=SEED, n_init=30, max_iter=500)
    raw_labels = model.fit_predict(x)
    contingency = pd.crosstab(pd.Series(reference_labels, name="stable"), pd.Series(raw_labels, name="fitted"))
    row_ind, col_ind = linear_sum_assignment(-contingency.to_numpy())
    source_to_stable = {int(source): int(stable) for stable, source in zip(row_ind, col_ind)}
    ordered_centers = np.empty_like(model.cluster_centers_)
    for source, stable in source_to_stable.items():
        ordered_centers[stable] = model.cluster_centers_[source]
    model.cluster_centers_ = ordered_centers
    model.labels_ = np.array([source_to_stable[int(label)] for label in raw_labels], dtype=int)
    model.stable_cluster_id_mapping_ = source_to_stable
    final_labels = model.predict(x)
    return model, final_labels, source_to_stable


def build_profile_statistics(matrix, weights, labels):
    work = matrix[[ID_COL, ECONOMY_COL] + FEATURES].copy()
    work["cluster_id"] = labels
    work = work.merge(weights, on=ID_COL, validate="one_to_one")
    overall_means = work[FEATURES].mean()
    weighted_overall = np.average(work[FEATURES], axis=0, weights=work[WEIGHT_COL])
    weighted_overall = pd.Series(weighted_overall, index=FEATURES)
    profile_rows, dimension_rows, gap_rows, population_rows, interpretation_rows = [], [], [], [], []
    total_weight = work[WEIGHT_COL].sum()
    for cluster in range(K):
        group = work[work.cluster_id == cluster]
        weight = group[WEIGHT_COL]
        means = group[FEATURES].mean()
        medians = group[FEATURES].median()
        stds = group[FEATURES].std(ddof=1)
        weighted_means = pd.Series(np.average(group[FEATURES], axis=0, weights=weight), index=FEATURES)
        gaps = overall_means - means
        sorted_gaps = gaps.sort_values(ascending=False)
        weakest, second = sorted_gaps.index[0], sorted_gaps.index[1]
        strongest = gaps.idxmin()
        positive = gaps[gaps > 0].sort_values(ascending=False)
        strengths = [DIMENSIONS[f] for f in gaps.index if gaps[f] < 0]
        constraints = [DIMENSIONS[f] for f in gaps.index if gaps[f] > 0]
        profile_rows.append({
            "cluster_id": cluster, "profile_id": f"C02-P{cluster:02d}",
            "profile_name": PROFILE_NAMES[cluster], "profile_description": PROFILE_DESCRIPTIONS[cluster],
            "respondent_count": int(len(group)),
            "unweighted_population_percent": float(len(group) / len(work) * 100),
            "weighted_population_percent": float(weight.sum() / total_weight * 100),
            "weakest_dimension_relative_to_cohort": DIMENSIONS[weakest],
            "second_weakest_dimension_relative_to_cohort": DIMENSIONS[second],
            "strongest_dimension_relative_to_cohort": DIMENSIONS[strongest],
            "largest_relative_gap": float(gaps[weakest]),
            "secondary_relative_gaps": json.dumps({DIMENSIONS[f]: float(gaps[f]) for f in positive.index[1:]}),
            "main_relative_strengths": "; ".join(strengths),
            "main_relative_constraints": "; ".join(constraints),
            "suggested_support_areas": SUPPORT_AREAS[cluster],
            "interpretation_boundary": "descriptive cohort-relative pattern; not a causal finding or official benchmark",
        })
        for feature in FEATURES:
            dim = DIMENSIONS[feature]
            dim_rows = {
                "cluster_id": cluster, "profile_id": f"C02-P{cluster:02d}",
                "profile_name": PROFILE_NAMES[cluster], "feature": feature, "dimension": dim,
                "respondent_count": int(len(group)), "unweighted_mean": float(means[feature]),
                "unweighted_median": float(medians[feature]), "unweighted_standard_deviation": float(stds[feature]),
                "weighted_mean": float(weighted_means[feature]),
                "overall_unweighted_mean": float(overall_means[feature]),
                "overall_weighted_mean": float(weighted_overall[feature]),
            }
            dimension_rows.append(dim_rows)
            gap_rows.append({
                **dim_rows,
                "relative_gap_unweighted_overall_minus_cluster": float(overall_means[feature] - means[feature]),
                "nonnegative_shortfall_unweighted": float(max(overall_means[feature] - means[feature], 0.0)),
                "relative_gap_weighted_overall_minus_cluster": float(weighted_overall[feature] - weighted_means[feature]),
                "nonnegative_shortfall_weighted": float(max(weighted_overall[feature] - weighted_means[feature], 0.0)),
                "gap_interpretation": "relative difference from cohort estimate; not an official financial-inclusion standard",
            })
        population_rows.append({
            "cluster_id": cluster, "profile_id": f"C02-P{cluster:02d}",
            "profile_name": PROFILE_NAMES[cluster], "respondent_count": int(len(group)),
            "unweighted_population_percent": float(len(group) / len(work) * 100),
            "weighted_population_percent": float(weight.sum() / total_weight * 100),
            "economies_represented": int(group[ECONOMY_COL].nunique()),
            "survey_weight_sum": float(weight.sum()),
            "population_estimate_scope": "weighted clustering cohort represented in 75 economies",
        })
        interpretation_rows.append({
            "cluster_id": cluster, "profile_id": f"C02-P{cluster:02d}",
            "profile_name": PROFILE_NAMES[cluster], "profile_description": PROFILE_DESCRIPTIONS[cluster],
            "relative_gap_dimensions": "; ".join(constraints),
            "relative_strength_dimensions": "; ".join(strengths),
            "dominant_gap": DIMENSIONS[weakest], "second_gap": DIMENSIONS[second],
            "largest_relative_gap": float(gaps[weakest]),
            "multiple_simultaneous_gaps": bool(len(positive) >= 2),
            "main_distinguishing_pattern": "; ".join([DIMENSIONS[weakest], DIMENSIONS[strongest]]),
            "suggested_support_areas": SUPPORT_AREAS[cluster],
            "causal_claim": False, "absolute_benchmark_used": False,
        })
    return work, pd.DataFrame(profile_rows), pd.DataFrame(dimension_rows), pd.DataFrame(gap_rows), pd.DataFrame(population_rows), pd.DataFrame(interpretation_rows), overall_means, weighted_overall


def economy_distribution(work):
    result = []
    for economy, group in work.groupby(ECONOMY_COL, sort=True):
        denominator = group[WEIGHT_COL].sum()
        for cluster in range(K):
            part = group[group.cluster_id == cluster]
            result.append({
                ECONOMY_COL: economy, "cluster_id": cluster,
                "profile_id": f"C02-P{cluster:02d}", "profile_name": PROFILE_NAMES[cluster],
                "economy_respondents": int(len(group)), "cluster_respondents": int(len(part)),
                "within_economy_percent_unweighted": float(len(part) / len(group) * 100),
                "within_economy_percent_weighted": float(part[WEIGHT_COL].sum() / denominator * 100),
                "sample_size_warning": bool(len(group) < 100),
                "warning_threshold_respondents": 100,
            })
    return pd.DataFrame(result)


def candidate_comparison(advanced, stability, scenario_b_ari):
    records = []
    for k in [2, 3, 4, 5]:
        row = advanced[(advanced.algorithm == "KMeans") & (advanced.k == k)].iloc[0]
        st = stability[(stability.algorithm == "KMeans") & (stability.k == k)].iloc[0]
        selected = k == K
        reason = (
            "Selected: stable five-profile solution adds a distinct resilience-constrained profile alongside a broadly strong profile; modest clusters remain interpretable and above 11% each. Lower silhouette is acknowledged."
            if selected else "Retained as a comparison candidate; fewer profiles provide less separation of the observed multidimensional gap patterns."
        )
        records.append({
            "algorithm": "KMeans", "k": k, "selected_primary_solution": selected,
            "silhouette_score": float(row.silhouette_score),
            "davies_bouldin_score": float(row.davies_bouldin_score),
            "calinski_harabasz_score": float(row.calinski_harabasz_score),
            "minimum_cluster_percent": float(row.minimum_cluster_percent),
            "between_cluster_variance_share": float(advanced[(advanced.algorithm == "KMeans") & (advanced.k == k)].merge(
                pd.read_csv(ADVANCED_DIR / "343_cluster_distinctiveness_comparison.csv").query("algorithm == 'KMeans' and scope == 'solution_overall'")[['k','between_cluster_variance_share']], on='k', suffixes=('', '_d')).iloc[0].between_cluster_variance_share_d),
            "mean_seed_ari": float(st.mean_seed_ari),
            "mean_subsample_ari": float(st.mean_subsample_ari_on_full_matrix),
            "scenario_b_agreement_ari": float(scenario_b_ari[str(k)]),
            "selection_reason": reason,
        })
    return pd.DataFrame(records)


def main():
    matrix, weights = load_inputs()
    advanced_profiles = pd.read_csv(ADVANCED_DIR / "341_cluster_dimension_profiles.csv")
    advanced_gaps = pd.read_csv(ADVANCED_DIR / "342_cluster_gap_analysis.csv")
    advanced_comparison = pd.read_csv(ADVANCED_DIR / "346_candidate_solution_comparison.csv")
    stability = pd.read_csv(ADVANCED_DIR / "344_cluster_stability_results.csv")
    stage2r_labels = pd.read_csv(ADVANCED_DIR / "349_shortlisted_respondent_assignments.csv", usecols=[ID_COL, "kmeans_k5"])
    if not stage2r_labels[ID_COL].equals(matrix[ID_COL]):
        raise ValueError("Stage 2O-R respondent assignments do not align with the final Scenario A matrix.")
    x = matrix[FEATURES].to_numpy(dtype=float)
    model, labels, id_mapping = fit_stable_model(x, stage2r_labels["kmeans_k5"].to_numpy())
    agreement_ari = adjusted_rand_score(stage2r_labels["kmeans_k5"], labels)
    if agreement_ari < 0.999:
        raise ValueError(f"Refitted model does not reproduce Stage 2O-R k=5 assignment (ARI={agreement_ari:.6f}).")
    work, taxonomy, dimensions, gaps, population, interpretations, overall, weighted_overall = build_profile_statistics(matrix, weights, labels)
    assignments = work.copy()
    assignments["profile_id"] = assignments["cluster_id"].map(lambda c: f"C02-P{int(c):02d}")
    assignments["profile_name"] = assignments["cluster_id"].map(PROFILE_NAMES)
    centroids = model.cluster_centers_
    assignments["distance_to_assigned_centroid"] = [float(np.linalg.norm(row - centroids[int(label)])) for row, label in zip(x, labels)]
    economy = economy_distribution(work)

    b = pd.read_csv(SCENARIO_B_FILE, low_memory=False)
    b = matrix[[ID_COL]].merge(b[[ID_COL] + FEATURES], on=ID_COL, validate="one_to_one")
    if b[FEATURES].isna().any().any():
        raise ValueError("Scenario B is incomplete for selected Scenario A cohort; no imputation is performed.")
    scenario_b_labels = KMeans(n_clusters=K, random_state=SEED, n_init=30, max_iter=500).fit_predict(b[FEATURES].to_numpy(dtype=float))
    scenario_b_ari = float(adjusted_rand_score(labels, scenario_b_labels))
    r_summary = json.loads((ADVANCED_DIR / "348_stage2o_r_run_summary.json").read_text(encoding="utf-8"))
    scenario_b_reported_ari = r_summary["scenario_b_sensitivity"]["kmeans_ari"]["5"]

    selection = candidate_comparison(advanced_comparison, stability, r_summary["scenario_b_sensitivity"]["kmeans_ari"])
    selection["scenario_b_refit_agreement_ari"] = np.nan
    selection.loc[selection.k == K, "scenario_b_refit_agreement_ari"] = scenario_b_ari
    selection["stage2o_r_reproduction_ari"] = np.nan
    selection.loc[selection.k == K, "stage2o_r_reproduction_ari"] = agreement_ari

    profile_mapping = {
        str(cluster): {
            "profile_id": f"C02-P{cluster:02d}", "profile_name": PROFILE_NAMES[cluster],
            "dimension_means": {feature: float(taxonomy_row[feature]) for feature in []},
        }
        for cluster in range(K)
    }
    for cluster in range(K):
        row = work[work.cluster_id == cluster][FEATURES].mean()
        profile_mapping[str(cluster)]["dimension_means"] = {feature: float(row[feature]) for feature in FEATURES}
    model_metadata = {
        "stage": "2O-S", "model_type": "sklearn.cluster.KMeans", "cluster_count": K,
        "feature_columns": FEATURES, "feature_range": [0.0, 1.0], "random_seed": SEED,
        "model_configuration": {"n_init": 30, "max_iter": 500, "algorithm": "lloyd"},
        "profile_id_mapping": profile_mapping,
        "overall_dimension_means": {feature: float(overall[feature]) for feature in FEATURES},
        "scoring_configuration_reference": str(SCORING_SCRIPT),
        "scenario": "A conservative transaction scoring; primary",
        "survey_weight_used_as_feature": False,
        "respondents": int(len(matrix)), "economies": int(matrix[ECONOMY_COL].nunique()),
        "input_dataset": str(MATRIX_FILE), "input_dataset_sha256": sha256_file(MATRIX_FILE),
        "stage2o_r_assignment_reproduction_ari": agreement_ari,
        "fit_to_stable_cluster_id_mapping": {str(k): int(v) for k, v in id_mapping.items()},
    }
    bundle = {"model": model, "metadata": model_metadata}
    joblib.dump(bundle, MODEL_FILE, compress=3)
    model_hash = sha256_file(MODEL_FILE)
    model_metadata["model_artifact"] = str(MODEL_FILE)
    model_metadata["model_artifact_sha256"] = model_hash
    with open(MODEL_METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(model_metadata, file, indent=2)

    outputs = {
        "360_final_cluster_selection_comparison.csv": selection,
        "361_final_profile_taxonomy.csv": taxonomy,
        "362_final_profile_dimension_scores.csv": dimensions,
        "363_final_profile_gap_analysis.csv": gaps,
        "364_final_profile_population_distribution.csv": population,
        "365_final_profile_economy_distribution.csv": economy,
        "366_final_profile_interpretation_report.csv": interpretations,
        "367_final_cluster_assignments.csv": assignments,
    }
    for name, frame in outputs.items():
        frame.to_csv(REPORT_DIR / name, index=False)
    summary = {
        "stage": "2O-S", "status": "FINAL_KMEANS_K5_SELECTED",
        "selected_algorithm": "KMeans", "selected_k": K,
        "selection_basis": "joint statistical and substantive review; stable profiles, acceptable minimum cluster share, useful resilience-constrained distinction, and more detailed multidimensional gap taxonomy",
        "silhouette_limitation": "k=5 silhouette is lower than k=2, k=3, and k=4; selection does not optimize silhouette alone",
        "scenario_b": {
            "reported_stage2o_r_ari": float(scenario_b_reported_ari),
            "refit_k5_ari": scenario_b_ari,
            "sensitivity_limit": "Scenario B changes only the scoring of no-transaction responses in digital financial usage; agreement is not an independent validation and Scenario A remains primary",
        },
        "stage2o_r_assignment_reproduction_ari": agreement_ari,
        "respondents": int(len(matrix)), "economies": int(matrix[ECONOMY_COL].nunique()),
        "feature_columns_in_order": FEATURES, "random_seed": SEED,
        "cluster_id_semantics": "stable algorithmic identifiers; IDs do not indicate rank or quality",
        "scoring_reference": str(SCORING_SCRIPT),
        "input_files": {str(path): sha256_file(path) for path in [MATRIX_FILE, FEATURE_FILE, SCENARIO_B_FILE]},
        "model_artifact": str(MODEL_FILE), "model_artifact_sha256": model_hash,
        "model_metadata": str(MODEL_METADATA_FILE),
        "model_metadata_sha256": sha256_file(MODEL_METADATA_FILE),
        "outputs": {name: {"path": str(REPORT_DIR / name), "sha256": sha256_file(REPORT_DIR / name)} for name in outputs},
        "supervised_learning_performed": False, "country_held_out_validation_performed": False,
        "causal_claims": False, "official_benchmark_thresholds_used": False,
    }
    with open(REPORT_DIR / "368_final_profile_selection_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps({"status": summary["status"], "respondents": len(matrix), "economies": matrix[ECONOMY_COL].nunique(), "scenario_b_k5_ari": scenario_b_ari, "model": str(MODEL_FILE), "report_dir": str(REPORT_DIR)}, indent=2))
    print("\nFinal profiles:")
    print(taxonomy[["cluster_id", "profile_name", "respondent_count", "unweighted_population_percent", "weighted_population_percent", "weakest_dimension_relative_to_cohort", "largest_relative_gap"]].to_string(index=False))


if __name__ == "__main__":
    main()
