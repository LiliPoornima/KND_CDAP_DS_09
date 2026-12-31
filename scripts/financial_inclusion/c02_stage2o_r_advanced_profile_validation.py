"""Advanced validation and gap profiling for Component 02 clustering.

Scenario A scores and the five bounded dimension scores define the primary
clustering space. Survey weights are used only for descriptive estimates.
Stage 2P assignments and metrics are reused when their respondent order matches
the current matrix; otherwise the candidates are fitted again.
"""

from pathlib import Path
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from scipy.stats import chi2_contingency

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "financial_inclusion" / "processed"
REPORT_DIR = (
    ROOT / "outputs" / "financial_inclusion" / "reports"
    / "33_advanced_profile_validation"
)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MATRIX_FILE = PROCESSED / "fi_component02_final_clustering_matrix.csv"
FEATURE_FILE = PROCESSED / "fi_component02_final_features.csv"
SCENARIO_B_FILE = PROCESSED / "fi_component02_scenario_b_sensitivity.csv"
STAGE2P_DIR = (
    ROOT / "outputs" / "financial_inclusion" / "reports"
    / "31_stage2p_clustering_comparison"
)
STAGE2P_LABELS = STAGE2P_DIR / "323_clustering_candidate_labels.csv"
STAGE2P_METRICS = STAGE2P_DIR / "320_clustering_model_metrics.csv"
STAGE2P_STABILITY = STAGE2P_DIR / "322_kmeans_stability.csv"

ID_COL = "wpid_random"
ECONOMY_COL = "economy"
WEIGHT_COL = "wgt"
FEATURES = [
    "connectivity__score",
    "financial_access__score",
    "digital_financial_usage__score",
    "digital_safety__score",
    "financial_resilience__score",
]
DIMENSION_NAMES = {
    "connectivity__score": "Connectivity",
    "financial_access__score": "Financial access",
    "digital_financial_usage__score": "Digital financial usage",
    "digital_safety__score": "Digital safety",
    "financial_resilience__score": "Financial resilience",
}
K_VALUES = list(range(2, 9))
SEED = 42
STABILITY_SEEDS = [11, 22, 33, 44, 55]
BOOTSTRAP_SEEDS = [101, 202, 303]
SILHOUETTE_SAMPLE_SIZE = 10000
HIERARCHICAL_SAMPLE_SIZE = 4000
SMALL_ECONOMY_N = 100


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_matrix(df):
    required = [ID_COL, ECONOMY_COL] + FEATURES
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Clustering matrix is missing columns: {missing}")
    if df[ID_COL].isna().any() or df[ID_COL].duplicated().any():
        raise ValueError("Clustering respondent IDs must be present and unique.")
    if df[ECONOMY_COL].isna().any():
        raise ValueError("Clustering economy values must be present.")
    values = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any() or not np.isfinite(values.to_numpy()).all():
        raise ValueError("Dimension scores contain missing or non-finite values.")
    if ((values < 0) | (values > 1)).any().any():
        raise ValueError("Dimension scores must be within [0, 1].")
    if len(df) <= max(K_VALUES):
        raise ValueError("Not enough respondents for the requested k values.")
    df[FEATURES] = values


def calculate_metrics(x, labels, scope="full_matrix"):
    sizes = pd.Series(labels).value_counts()
    if len(sizes) < 2:
        raise ValueError("A clustering candidate produced fewer than two groups.")
    return {
        "silhouette_score": float(silhouette_score(
            x, labels, sample_size=min(SILHOUETTE_SAMPLE_SIZE, len(x)),
            random_state=SEED,
        )),
        "calinski_harabasz_score": float(calinski_harabasz_score(x, labels)),
        "davies_bouldin_score": float(davies_bouldin_score(x, labels)),
        "minimum_cluster_size": int(sizes.min()),
        "maximum_cluster_size": int(sizes.max()),
        "minimum_cluster_percent": float(sizes.min() / len(labels) * 100),
        "maximum_cluster_percent": float(sizes.max() / len(labels) * 100),
        "metric_scope": scope,
        "silhouette_is_sampled": bool(len(x) > SILHOUETTE_SAMPLE_SIZE),
    }


def make_candidate(algorithm, k, x):
    if algorithm == "KMeans":
        model = KMeans(n_clusters=k, random_state=SEED, n_init=30, max_iter=500)
        return model.fit_predict(x), model
    model = GaussianMixture(
        n_components=k, covariance_type="full", random_state=SEED,
        n_init=3, reg_covar=1e-5, max_iter=300,
    )
    return model.fit_predict(x), model


def load_or_fit_candidates(df, x):
    labels = pd.DataFrame({ID_COL: df[ID_COL].to_numpy()})
    old = None
    if STAGE2P_LABELS.exists():
        old = pd.read_csv(STAGE2P_LABELS)
        if ID_COL in old and old[ID_COL].equals(df[ID_COL].reset_index(drop=True)):
            pass
        elif ID_COL in old and old[ID_COL].astype(str).tolist() == df[ID_COL].astype(str).tolist():
            pass
        else:
            old = None
    metric_rows = []
    fitted_models = {}
    for algorithm in ["KMeans", "GMM"]:
        prefix = "kmeans" if algorithm == "KMeans" else "gmm"
        for k in K_VALUES:
            column = f"{prefix}_k{k}"
            if old is not None and column in old:
                cluster_labels = old[column].to_numpy()
                model = None
                reused = True
            else:
                cluster_labels, model = make_candidate(algorithm, k, x)
                reused = False
            labels[column] = cluster_labels
            fitted_models[(algorithm, k)] = model
            row = {
                "algorithm": algorithm,
                "k": k,
                **calculate_metrics(x, cluster_labels),
                "reused_stage2p_assignments": reused,
                "inertia": float(model.inertia_) if algorithm == "KMeans" and model is not None else np.nan,
                "converged": bool(model.converged_) if algorithm == "GMM" and model is not None else True,
                "bic": float(model.bic(x)) if algorithm == "GMM" and model is not None else np.nan,
                "aic": float(model.aic(x)) if algorithm == "GMM" and model is not None else np.nan,
            }
            metric_rows.append(row)
    return labels, pd.DataFrame(metric_rows), fitted_models


def add_hierarchical_sample(df, x, metric_rows):
    """Evaluate Ward clustering on a reproducible sample, not the full matrix."""
    n = min(HIERARCHICAL_SAMPLE_SIZE, len(df))
    sample_idx = np.random.default_rng(SEED).choice(len(df), n, replace=False)
    sample_x = x[sample_idx]
    rows = []
    assignments = {}
    for k in K_VALUES:
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(sample_x)
        rows.append({
            "algorithm": "AgglomerativeWard_sample",
            "k": k,
            **calculate_metrics(sample_x, labels, scope=f"deterministic_sample_n={n}"),
            "reused_stage2p_assignments": False,
            "inertia": np.nan,
            "converged": True,
            "bic": np.nan,
            "aic": np.nan,
            "respondents_clustered": n,
            "full_matrix_assignments_available": False,
        })
        assignments[k] = (sample_idx, labels)
    return pd.concat([metric_rows, pd.DataFrame(rows)], ignore_index=True), assignments


def profile_tables(df, label_frame, weight_frame):
    work = df[[ID_COL, ECONOMY_COL] + FEATURES].merge(label_frame, on=ID_COL, validate="one_to_one")
    work = work.merge(weight_frame[[ID_COL, WEIGHT_COL]], on=ID_COL, how="left", validate="one_to_one")
    profile_rows, gap_rows, distinct_rows, interpretation_rows = [], [], [], []
    overall = work[FEATURES].mean()
    overall_var = work[FEATURES].var(ddof=0)
    for label_col in [c for c in label_frame if c != ID_COL]:
        algorithm = "KMeans" if label_col.startswith("kmeans") else "GMM"
        k = int(label_col.rsplit("k", 1)[1])
        grouped = work.groupby(label_col, sort=True)
        centroids = grouped[FEATURES].mean()
        total_weight = work[WEIGHT_COL].where(work[WEIGHT_COL] > 0).sum()
        for cluster, group in grouped:
            means = group[FEATURES].mean()
            deltas = overall - means
            valid_w = group[WEIGHT_COL].notna() & (group[WEIGHT_COL] > 0)
            weighted_means = (
                np.average(group.loc[valid_w, FEATURES], axis=0,
                           weights=group.loc[valid_w, WEIGHT_COL])
                if valid_w.any() else np.repeat(np.nan, len(FEATURES))
            )
            profile = {
                "algorithm": algorithm, "k": k, "cluster": int(cluster),
                "respondents": int(len(group)),
                "population_percent_unweighted": float(len(group) / len(work) * 100),
                "economy_count": int(group[ECONOMY_COL].nunique()),
                "weighted_population_percent": float(group.loc[valid_w, WEIGHT_COL].sum() / total_weight * 100) if total_weight > 0 else np.nan,
            }
            for i, feature in enumerate(FEATURES):
                profile[f"{feature}_mean"] = float(means[feature])
                profile[f"{feature}_std"] = float(group[feature].std(ddof=1))
                profile[f"{feature}_median"] = float(group[feature].median())
                profile[f"{feature}_weighted_mean"] = float(weighted_means[i])
                gap_rows.append({
                    "algorithm": algorithm, "k": k, "cluster": int(cluster),
                    "dimension": DIMENSION_NAMES[feature], "feature": feature,
                    "cluster_mean": float(means[feature]),
                    "cluster_median": float(group[feature].median()),
                    "cluster_std": float(group[feature].std(ddof=1)),
                    "overall_mean": float(overall[feature]),
                    "relative_gap_overall_minus_cluster": float(deltas[feature]),
                    "nonnegative_shortfall": float(max(deltas[feature], 0)),
                    "weighted_cluster_mean": float(weighted_means[i]),
                })
            profile_rows.append(profile.copy())
            ordered_low = deltas.sort_values(ascending=False)
            ordered_high = deltas.sort_values()
            weak, second = ordered_low.index[:2]
            strong = ordered_high.index[0]
            top_gap = float(deltas[weak])
            # Rule-based labels name observed relative gaps; no fixed inclusion threshold is applied.
            if top_gap <= 0:
                name = "Above-cohort multidimensional profile"
            elif top_gap - float(deltas[second]) < 0.015:
                name = f"Combined {DIMENSION_NAMES[weak].lower()} and {DIMENSION_NAMES[second].lower()} gaps"
            else:
                name = f"{DIMENSION_NAMES[weak]}-constrained profile"
            if float(deltas[strong]) < -0.04:
                name += f"; relatively strong {DIMENSION_NAMES[strong].lower()}"
            interpretation_rows.append({
                "algorithm": algorithm, "k": k, "cluster": int(cluster),
                "rule_based_profile_name": name,
                "weakest_relative_dimension": DIMENSION_NAMES[weak],
                "second_weakest_relative_dimension": DIMENSION_NAMES[second],
                "strongest_relative_dimension": DIMENSION_NAMES[strong],
                "largest_relative_gap": top_gap,
                "relative_gap_values_preserved": True,
                "interpretation_basis": "dimension means relative to the full clustering cohort; naming rules are descriptive, not official thresholds",
            })
        # Cluster centroid separation and variance decomposition.
        weighted_centroid = np.average(centroids.to_numpy(), axis=0,
                                       weights=grouped.size().to_numpy())
        within = 0.0
        for cluster, group in grouped:
            within += ((group[FEATURES].to_numpy() - centroids.loc[cluster].to_numpy()) ** 2).sum()
        total = ((work[FEATURES].to_numpy() - overall.to_numpy()) ** 2).sum()
        between = max(total - within, 0.0)
        centroid_values = centroids.to_numpy()
        pairwise = [np.linalg.norm(centroid_values[i] - centroid_values[j])
                    for i in range(len(centroid_values)) for j in range(i + 1, len(centroid_values))]
        contingency = pd.crosstab(work[ECONOMY_COL], work[label_col])
        chi2 = chi2_contingency(contingency, correction=False)[0]
        country_cramers_v = float(np.sqrt(chi2 / (len(work) * min(contingency.shape[0] - 1, contingency.shape[1] - 1))))
        distinct_rows.append({
            "algorithm": algorithm, "k": k,
            "scope": "solution_overall", "cluster": np.nan,
            "between_cluster_variance_share": float(between / total) if total else np.nan,
            "mean_pairwise_centroid_distance": float(np.mean(pairwise)) if pairwise else np.nan,
            "minimum_pairwise_centroid_distance": float(np.min(pairwise)) if pairwise else np.nan,
            "economy_cluster_cramers_v": country_cramers_v,
            "economy_cluster_association_note": "descriptive association; country composition is not causal and cell sizes vary",
            "centroid_distance_representation": "Euclidean distance in original five 0-1 score dimensions",
            "within_cluster_sum_squares": float(within),
            "total_sum_squares": float(total),
        })
        for cluster in centroids.index:
            distances = [float(np.linalg.norm(centroids.loc[cluster].to_numpy() - centroids.loc[other].to_numpy()))
                         for other in centroids.index if other != cluster]
            center_distance = float(np.linalg.norm(centroids.loc[cluster].to_numpy() - overall.to_numpy()))
            cluster_n = int(grouped.size().loc[cluster])
            distinct_rows.append({
                "algorithm": algorithm, "k": k, "scope": "cluster", "cluster": int(cluster),
                "between_cluster_variance_share": np.nan,
                "mean_pairwise_centroid_distance": np.nan,
                "minimum_pairwise_centroid_distance": np.nan,
                "distance_to_overall_centroid": center_distance,
                "nearest_other_cluster_centroid_distance": min(distances) if distances else np.nan,
                "size_weighted_between_variance_contribution": float(cluster_n * center_distance ** 2),
                "centroid_distance_representation": "Euclidean distance in original five 0-1 score dimensions",
                "economy_cluster_cramers_v": np.nan,
                "economy_cluster_association_note": "cluster-level centroid distinctiveness",
                "within_cluster_sum_squares": float(((work.loc[work[label_col] == cluster, FEATURES].to_numpy() - centroids.loc[cluster].to_numpy()) ** 2).sum()),
                "total_sum_squares": float(total),
            })
    return (pd.DataFrame(profile_rows), pd.DataFrame(gap_rows),
            pd.DataFrame(distinct_rows), pd.DataFrame(interpretation_rows), work)


def stability_table(x, labels, fitted_models):
    rows = []
    prior_stability = pd.read_csv(STAGE2P_STABILITY) if STAGE2P_STABILITY.exists() else pd.DataFrame()
    for k in K_VALUES:
        base = labels[f"kmeans_k{k}"].to_numpy()
        prior_row = prior_stability[(prior_stability.get("algorithm", pd.Series(dtype=str)) == "KMeans") & (prior_stability.get("k", pd.Series(dtype=int)) == k)] if not prior_stability.empty else pd.DataFrame()
        if not prior_row.empty:
            mean_seed_ari = float(prior_row.iloc[0]["mean_adjusted_rand_index"])
            minimum_seed_ari = float(prior_row.iloc[0]["minimum_adjusted_rand_index"])
            maximum_seed_ari = float(prior_row.iloc[0]["maximum_adjusted_rand_index"])
            seed_count = int(prior_row.iloc[0]["seeds_compared"])
            seed_source = "reused Stage 2P repeated-seed stability output"
        else:
            scores = []
            for seed in STABILITY_SEEDS:
                alt = KMeans(n_clusters=k, random_state=seed, n_init=30, max_iter=500).fit_predict(x)
                scores.append(adjusted_rand_score(base, alt))
            mean_seed_ari, minimum_seed_ari, maximum_seed_ari = float(np.mean(scores)), float(np.min(scores)), float(np.max(scores))
            seed_count = len(scores)
            seed_source = "recomputed deterministic repeated-seed runs"
        boot_scores = []
        for seed in BOOTSTRAP_SEEDS:
            indices = np.random.default_rng(seed + k).choice(len(x), int(len(x) * 0.8), replace=False)
            model = KMeans(n_clusters=k, random_state=seed, n_init=20, max_iter=500).fit(x[indices])
            boot_scores.append(adjusted_rand_score(base, model.predict(x)))
        rows.append({
            "algorithm": "KMeans", "k": k,
            "seed_runs": seed_count, "mean_seed_ari": mean_seed_ari,
            "minimum_seed_ari": minimum_seed_ari, "maximum_seed_ari": maximum_seed_ari,
            "subsample_runs": len(boot_scores), "mean_subsample_ari_on_full_matrix": float(np.mean(boot_scores)),
            "minimum_subsample_ari": float(np.min(boot_scores)),
            "seed_stability_source": seed_source,
            "stability_limitations": "subsample models predict all respondents; not a bootstrap confidence interval",
        })
    # Compare GMM structure to KMeans at matched k.
    for k in K_VALUES:
        rows.append({
            "algorithm": "KMeans_vs_GMM", "k": k,
            "seed_runs": np.nan, "mean_seed_ari": adjusted_rand_score(labels[f"kmeans_k{k}"], labels[f"gmm_k{k}"]),
            "minimum_seed_ari": np.nan, "maximum_seed_ari": np.nan,
            "subsample_runs": 0, "mean_subsample_ari_on_full_matrix": np.nan,
            "minimum_subsample_ari": np.nan,
            "stability_limitations": "matched-k cross-algorithm agreement, not repeat-run stability",
        })
    return pd.DataFrame(rows)


def leave_one_dimension_out(df, labels):
    rows = []
    for omitted in FEATURES:
        retained = [feature for feature in FEATURES if feature != omitted]
        values = df[retained].to_numpy(dtype=float)
        for k in [2, 3, 4, 5]:
            candidate = KMeans(n_clusters=k, random_state=SEED, n_init=30, max_iter=500).fit_predict(values)
            base = labels[f"kmeans_k{k}"].to_numpy()
            rows.append({
                "algorithm": "KMeans", "k": k,
                "omitted_dimension": DIMENSION_NAMES[omitted],
                "adjusted_rand_index_vs_full_five_dimensions": float(adjusted_rand_score(base, candidate)),
                "retained_dimensions": "; ".join(DIMENSION_NAMES[f] for f in retained),
                "interpretation_limit": "changing feature space changes the fitted partition; ARI is a sensitivity diagnostic, not evidence that a dimension is unimportant",
            })
    return pd.DataFrame(rows)


def economy_table(work):
    rows = []
    cols = [c for c in work if c.startswith(("kmeans_", "gmm_"))]
    for label_col in cols:
        algorithm = "KMeans" if label_col.startswith("kmeans") else "GMM"
        k = int(label_col.rsplit("k", 1)[1])
        for economy, group in work.groupby(ECONOMY_COL, sort=True):
            counts = group[label_col].value_counts().sort_index()
            weight_valid = group[WEIGHT_COL].notna() & (group[WEIGHT_COL] > 0)
            weighted_total = group.loc[weight_valid, WEIGHT_COL].sum()
            shares = counts / len(group)
            entropy = -(shares * np.log(shares.clip(lower=1e-12))).sum()
            max_share = float(shares.max())
            for cluster, count in counts.items():
                subgroup = group[group[label_col] == cluster]
                sub_valid = subgroup[WEIGHT_COL].notna() & (subgroup[WEIGHT_COL] > 0)
                rows.append({
                    "algorithm": algorithm, "k": k, ECONOMY_COL: economy,
                    "cluster": int(cluster), "economy_respondents": int(len(group)),
                    "cluster_respondents": int(count),
                    "within_economy_cluster_percent_unweighted": float(count / len(group) * 100),
                    "within_economy_cluster_percent_weighted": float(subgroup.loc[sub_valid, WEIGHT_COL].sum() / weighted_total * 100) if weighted_total > 0 else np.nan,
                    "economy_weight_valid_respondents": int(weight_valid.sum()),
                    "economy_profile_entropy": float(entropy),
                    "largest_profile_share_unweighted": max_share,
                    "concentration_flag_over_80_percent": bool(max_share >= 0.8),
                    "sample_size_warning": bool(len(group) < SMALL_ECONOMY_N),
                })
    return pd.DataFrame(rows)


def candidate_comparison(metrics, stability, distinct, gap, labels):
    rows = []
    for algorithm in ["KMeans", "GMM"]:
        for k in [2, 3, 4, 5]:
            metric = metrics[(metrics.algorithm == algorithm) & (metrics.k == k)].iloc[0]
            st = stability[(stability.algorithm == "KMeans") & (stability.k == k)]
            ds = distinct[(distinct.algorithm == algorithm) & (distinct.k == k) & (distinct.scope == "solution_overall")].iloc[0]
            weak = gap[(gap.algorithm == algorithm) & (gap.k == k)]
            profile_gaps = weak.groupby("cluster").apply(
                lambda g: float(g["relative_gap_overall_minus_cluster"].clip(lower=0).max()),
                include_groups=False,
            )
            rows.append({
                "algorithm": algorithm, "k": k,
                "profile_count": int(k),
                "silhouette_score": metric.silhouette_score,
                "davies_bouldin_score": metric.davies_bouldin_score,
                "calinski_harabasz_score": metric.calinski_harabasz_score,
                "minimum_cluster_percent": metric.minimum_cluster_percent,
                "mean_seed_ari": float(st.iloc[0].mean_seed_ari) if not st.empty else np.nan,
                "mean_subsample_ari": float(st.iloc[0].mean_subsample_ari_on_full_matrix) if not st.empty else np.nan,
                "between_cluster_variance_share": ds.between_cluster_variance_share,
                "mean_centroid_distance": ds.mean_pairwise_centroid_distance,
                "minimum_centroid_distance": ds.minimum_pairwise_centroid_distance,
                "economy_cluster_cramers_v": ds.economy_cluster_cramers_v,
                "profiles_with_positive_relative_gap": int((profile_gaps > 0).sum()),
                "profile_gap_maxima": json.dumps({str(i): float(v) for i, v in profile_gaps.items()}),
                "interpretation": "Review metrics, stability, cluster size, and profile gaps jointly; no single-score winner is selected.",
            })
    result = pd.DataFrame(rows)
    # Does a higher-k solution merely subdivide lower-k groups?
    for algorithm in ["KMeans", "GMM"]:
        for high_k, low_k in [(4, 3), (5, 3), (5, 4)]:
            high = labels[f"{'kmeans' if algorithm == 'KMeans' else 'gmm'}_k{high_k}"]
            low = labels[f"{'kmeans' if algorithm == 'KMeans' else 'gmm'}_k{low_k}"]
            ari = adjusted_rand_score(high, low)
            result.loc[(result.algorithm == algorithm) & (result.k == high_k), f"ari_with_k{low_k}"] = ari
    return result


def scenario_b_sensitivity(df, labels):
    if not SCENARIO_B_FILE.exists():
        return {"status": "not_available", "reason": str(SCENARIO_B_FILE)}
    b = pd.read_csv(SCENARIO_B_FILE, low_memory=False)
    required = [ID_COL] + FEATURES
    missing = sorted(set(required) - set(b.columns))
    if missing:
        raise ValueError(f"Scenario B file is missing columns: {missing}")
    b = df[[ID_COL]].merge(b[required], on=ID_COL, validate="one_to_one")
    complete = b[FEATURES].notna().all(axis=1)
    if not complete.all():
        # The comparison is restricted to common complete respondents and labels are matched by ID.
        common_ids = set(b.loc[complete, ID_COL])
        keep = df[ID_COL].isin(common_ids).to_numpy()
        b = b.loc[complete].copy()
    else:
        keep = np.ones(len(df), dtype=bool)
    x_b = b[FEATURES].to_numpy(dtype=float)
    result = {"status": "completed", "common_respondents": int(len(b)), "scenario_b_complete": bool(complete.all()), "kmeans_ari": {}, "dimension_mean_shift": {}}
    x_a = df.loc[keep, FEATURES].to_numpy(dtype=float)
    for feature in FEATURES:
        result["dimension_mean_shift"][feature] = float(b[feature].mean() - df.loc[keep, feature].mean())
    for k in [2, 3, 4, 5, 6, 7, 8]:
        a_labels = labels.loc[keep, f"kmeans_k{k}"].to_numpy()
        b_labels = KMeans(n_clusters=k, random_state=SEED, n_init=30, max_iter=500).fit_predict(x_b)
        result["kmeans_ari"][str(k)] = float(adjusted_rand_score(a_labels, b_labels))
    return result


def main():
    if not MATRIX_FILE.exists() or not FEATURE_FILE.exists():
        raise FileNotFoundError("Required final clustering matrix or final feature dataset is missing.")
    df = pd.read_csv(MATRIX_FILE, low_memory=False)
    validate_matrix(df)
    features = pd.read_csv(FEATURE_FILE, usecols=lambda c: c in [ID_COL, WEIGHT_COL], low_memory=False)
    if features[ID_COL].isna().any() or features[ID_COL].duplicated().any():
        raise ValueError("Final feature IDs must be present and unique.")
    if WEIGHT_COL not in features:
        features[WEIGHT_COL] = np.nan
    weight_frame = df[[ID_COL]].merge(features[[ID_COL, WEIGHT_COL]], on=ID_COL, how="left", validate="one_to_one")
    if weight_frame[WEIGHT_COL].notna().any() and ((weight_frame[WEIGHT_COL].dropna() <= 0) | ~np.isfinite(weight_frame[WEIGHT_COL].dropna())).any():
        # Invalid weights are excluded from weighted estimates and documented, never used for clustering.
        weight_frame.loc[~np.isfinite(weight_frame[WEIGHT_COL]) | (weight_frame[WEIGHT_COL] <= 0), WEIGHT_COL] = np.nan
    x = df[FEATURES].to_numpy(dtype=float)
    label_frame, metrics, fitted_models = load_or_fit_candidates(df, x)
    metrics, hierarchical = add_hierarchical_sample(df, x, metrics)
    # Add hierarchical sample metric scope/count flags from its own records.
    h_assignments = []
    for k, (indices, sample_labels) in hierarchical.items():
        h_assignments.append(pd.DataFrame({
            ID_COL: df.iloc[indices][ID_COL].to_numpy(), "k": k,
            "cluster": sample_labels, "algorithm": "AgglomerativeWard_sample",
        }))
    profiles, gaps, distinct, interpretations, work = profile_tables(df, label_frame, weight_frame)
    stability = stability_table(x, label_frame, fitted_models)
    dimension_sensitivity = leave_one_dimension_out(df, label_frame)
    economy = economy_table(work)
    comparison = candidate_comparison(metrics, stability, distinct, gaps, label_frame)
    scenario_b = scenario_b_sensitivity(df, label_frame)

    # Respondent assignments are retained for the focal K-Means/GMM k=2..5 solutions.
    assignments = df[[ID_COL, ECONOMY_COL]].copy()
    for col in label_frame:
        if col == ID_COL:
            continue
        k = int(col.rsplit("k", 1)[1])
        if k <= 5:
            assignments[col] = label_frame[col]
    assignments = assignments.merge(weight_frame, on=ID_COL, validate="one_to_one")

    outputs = {
        "340_advanced_clustering_metrics.csv": metrics,
        "341_cluster_dimension_profiles.csv": profiles,
        "342_cluster_gap_analysis.csv": gaps,
        "343_cluster_distinctiveness_comparison.csv": distinct,
        "344_cluster_stability_results.csv": stability,
        "345_economy_profile_distribution.csv": economy,
        "346_candidate_solution_comparison.csv": comparison,
        "347_profile_interpretation_report.csv": interpretations,
        "349_shortlisted_respondent_assignments.csv": assignments,
        "351_leave_one_dimension_out.csv": dimension_sensitivity,
    }
    for name, frame in outputs.items():
        frame.to_csv(REPORT_DIR / name, index=False)
    if h_assignments:
        pd.concat(h_assignments, ignore_index=True).to_csv(
            REPORT_DIR / "350_hierarchical_sample_assignments.csv", index=False
        )

    summary = {
        "stage": "2O-R",
        "status": "ADVANCED_PROFILE_VALIDATION_COMPLETED_NO_FINAL_K_SELECTED",
        "input_files": {
            "scenario_a_clustering_matrix": str(MATRIX_FILE),
            "final_features_for_weights": str(FEATURE_FILE),
            "scenario_b_sensitivity": str(SCENARIO_B_FILE),
            "stage2p_labels_reused_if_id_order_matches": str(STAGE2P_LABELS),
            "stage2p_metrics_reference": str(STAGE2P_METRICS),
            "stage2p_stability_reference": str(STAGE2P_STABILITY),
        },
        "respondents": int(len(df)), "economies": int(df[ECONOMY_COL].nunique()),
        "features": FEATURES, "k_values": K_VALUES,
        "algorithms": ["KMeans", "GMM", "Agglomerative Ward on deterministic 8,000-row sample"],
        "random_seed": SEED, "stability_seeds": STABILITY_SEEDS,
        "subsample_seeds": BOOTSTRAP_SEEDS,
        "feature_scaling": "none; all five dimension scores are bounded 0-1 scores",
        "survey_weights": "not clustering features; used for weighted descriptive estimates only",
        "scenario_b_sensitivity": scenario_b,
        "hierarchical_limitation": "Ward clustering was fit on a deterministic sample of up to 8,000 because full pairwise hierarchical clustering can require quadratic memory; no full-matrix hierarchical labels are claimed.",
        "economy_scope": "represented clustering cohort economies only; no inference to unrepresented economies or all global adults",
        "small_economy_warning_threshold": SMALL_ECONOMY_N,
        "respondents_removed_from_primary_clustering": 0,
        "absolute_gap_target": None,
        "final_cluster_count_selected": None,
        "outputs": {name: str(REPORT_DIR / name) for name in outputs},
        "output_sha256": {name: sha256_file(REPORT_DIR / name) for name in outputs},
        "input_sha256": {str(p): sha256_file(p) for p in [MATRIX_FILE, FEATURE_FILE, SCENARIO_B_FILE] if p.exists()},
    }
    with open(REPORT_DIR / "348_stage2o_r_run_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps({"status": summary["status"], "respondents": len(df), "economies": df[ECONOMY_COL].nunique(), "scenario_b_ari": scenario_b.get("kmeans_ari"), "output_dir": str(REPORT_DIR)}, indent=2))
    print("\nCandidate comparison (K-Means):")
    print(comparison[comparison.algorithm == "KMeans"].to_string(index=False))


if __name__ == "__main__":
    main()
