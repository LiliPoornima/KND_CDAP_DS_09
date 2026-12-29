
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------
# 1. Paths and configuration
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "financial_inclusion" / "processed"
    / "fi_component02_final_clustering_matrix.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "financial_inclusion" / "reports"
    / "31_stage2p_clustering_comparison"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
K_VALUES = range(2, 9)
STABILITY_SEEDS = [11, 22, 33, 44, 55]
SILHOUETTE_SAMPLE_SIZE = 10000

ID_COL = "wpid_random"
ECONOMY_COL = "economy"

FEATURES = [
    "connectivity__score",
    "financial_access__score",
    "digital_financial_usage__score",
    "digital_safety__score",
    "financial_resilience__score",
]



# ---------------------------------------------------------
# 2. Load and validate data
# ---------------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

required = [ID_COL, ECONOMY_COL] + FEATURES
missing_columns = [c for c in required if c not in df.columns]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

if df[ID_COL].isna().any():
    raise ValueError("Missing respondent IDs found.")

if df[ID_COL].duplicated().any():
    raise ValueError("Duplicate respondent IDs found.")

if df[FEATURES].isna().any().any():
    raise ValueError(
        "Missing dimension scores found. "
        "The clustering matrix must contain complete five-dimensional rows."
    )

X = df[FEATURES].astype(float)

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Non-finite feature values found.")

if ((X < 0) | (X > 1)).any().any():
    raise ValueError("Dimension scores outside the expected 0–1 range.")

if len(df) <= max(K_VALUES):
    raise ValueError("Not enough respondents for the requested k values.")

print("Input validation completed.")
print(f"Respondents: {len(df):,}")
print(f"Economies: {df[ECONOMY_COL].nunique()}")
print(f"Features: {len(FEATURES)}")


# ---------------------------------------------------------
# 3. Metric calculation
# ---------------------------------------------------------

def calculate_metrics(X_values, labels):
    cluster_sizes = pd.Series(labels).value_counts()

    if len(cluster_sizes) < 2:
        raise ValueError("Model produced fewer than two clusters.")

    silhouette = silhouette_score(
        X_values,
        labels,
        sample_size=min(SILHOUETTE_SAMPLE_SIZE, len(X_values)),
        random_state=RANDOM_STATE,
    )

    return {
        "silhouette_score": float(silhouette),
        "calinski_harabasz_score": float(
            calinski_harabasz_score(X_values, labels)
        ),
        "davies_bouldin_score": float(
            davies_bouldin_score(X_values, labels)
        ),
        "minimum_cluster_size": int(cluster_sizes.min()),
        "maximum_cluster_size": int(cluster_sizes.max()),
        "minimum_cluster_percent": float(
            cluster_sizes.min() / len(labels) * 100
        ),
        "maximum_cluster_percent": float(
            cluster_sizes.max() / len(labels) * 100
        ),
    }


# ---------------------------------------------------------
# 4. Compare K-Means and GMM
# ---------------------------------------------------------

X_values = X.to_numpy()

metric_records = []
label_data = pd.DataFrame({
    ID_COL: df[ID_COL],
    ECONOMY_COL: df[ECONOMY_COL],
})

profile_records = []

for k in K_VALUES:

    print(f"\nEvaluating k={k}")

    # ---------------- K-Means ----------------

    kmeans = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=30,
        max_iter=500,
    )

    kmeans_labels = kmeans.fit_predict(X_values)

    kmeans_metrics = calculate_metrics(X_values, kmeans_labels)

    metric_records.append({
        "algorithm": "KMeans",
        "k": k,
        **kmeans_metrics,
        "inertia": float(kmeans.inertia_),
        "converged": True,
        "bic": np.nan,
        "aic": np.nan,
    })

    label_data[f"kmeans_k{k}"] = kmeans_labels

    # ---------------- GMM ----------------

    gmm = GaussianMixture(
        n_components=k,
        covariance_type="full",
        random_state=RANDOM_STATE,
        n_init=3,
        reg_covar=1e-5,
        max_iter=300,
    )

    gmm_labels = gmm.fit_predict(X_values)

    gmm_metrics = calculate_metrics(X_values, gmm_labels)

    metric_records.append({
        "algorithm": "GMM",
        "k": k,
        **gmm_metrics,
        "inertia": np.nan,
        "converged": bool(gmm.converged_),
        "bic": float(gmm.bic(X_values)),
        "aic": float(gmm.aic(X_values)),
    })

    label_data[f"gmm_k{k}"] = gmm_labels

    # ---------------- Cluster profiles ----------------

    for algorithm, labels in [
        ("KMeans", kmeans_labels),
        ("GMM", gmm_labels),
    ]:
        profile_frame = df[[ECONOMY_COL]].copy()
        profile_frame["cluster"] = labels

        for feature in FEATURES:
            profile_frame[feature] = df[feature].values

        grouped = (
            profile_frame
            .groupby("cluster")
            .agg(
                respondents=(ECONOMY_COL, "size"),
                economy_count=(ECONOMY_COL, "nunique"),
                **{
                    feature: (feature, "mean")
                    for feature in FEATURES
                },
            )
            .reset_index()
        )

        grouped.insert(0, "algorithm", algorithm)
        grouped.insert(1, "k", k)

        profile_records.append(grouped)


# ---------------------------------------------------------
# 5. K-Means stability across random seeds
# ---------------------------------------------------------

stability_records = []

for k in K_VALUES:

    baseline = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=30,
        max_iter=500,
    ).fit_predict(X_values)

    seed_scores = []

    for seed in STABILITY_SEEDS:

        labels = KMeans(
            n_clusters=k,
            random_state=seed,
            n_init=30,
            max_iter=500,
        ).fit_predict(X_values)

        ari = adjusted_rand_score(baseline, labels)
        seed_scores.append(ari)

    stability_records.append({
        "algorithm": "KMeans",
        "k": k,
        "seeds_compared": len(STABILITY_SEEDS),
        "mean_adjusted_rand_index": float(np.mean(seed_scores)),
        "minimum_adjusted_rand_index": float(np.min(seed_scores)),
        "maximum_adjusted_rand_index": float(np.max(seed_scores)),
    })


# ---------------------------------------------------------
# 6. Economy-level cluster distribution
# ---------------------------------------------------------

economy_records = []

for column in label_data.columns:
    if not column.startswith(("kmeans_", "gmm_")):
        continue

    temp = label_data[[ECONOMY_COL, column]].copy()
    temp.columns = [ECONOMY_COL, "cluster"]

    counts = (
        temp.groupby([ECONOMY_COL, "cluster"])
        .size()
        .reset_index(name="respondents")
    )

    counts["model"] = column

    economy_records.append(counts)


# ---------------------------------------------------------
# 7. Save outputs
# ---------------------------------------------------------

metrics_df = pd.DataFrame(metric_records)
profiles_df = pd.concat(profile_records, ignore_index=True)
stability_df = pd.DataFrame(stability_records)

economy_df = pd.concat(economy_records, ignore_index=True)

metrics_df.to_csv(
    OUTPUT_DIR / "320_clustering_model_metrics.csv",
    index=False,
)

profiles_df.to_csv(
    OUTPUT_DIR / "321_clustering_profile_means.csv",
    index=False,
)

stability_df.to_csv(
    OUTPUT_DIR / "322_kmeans_stability.csv",
    index=False,
)

label_data.to_csv(
    OUTPUT_DIR / "323_clustering_candidate_labels.csv",
    index=False,
)

economy_df.to_csv(
    OUTPUT_DIR / "324_economy_cluster_distribution.csv",
    index=False,
)


# ---------------------------------------------------------
# 8. Run summary
# ---------------------------------------------------------

summary = {
    "stage": "2P",
    "input_file": str(INPUT_FILE),
    "respondents": int(len(df)),
    "economies": int(df[ECONOMY_COL].nunique()),
    "features": FEATURES,
    "algorithms": ["KMeans", "GMM"],
    "k_values": list(K_VALUES),
    "survey_weight_used_as_feature": False,
    "feature_scaling_performed": False,
    "imputation_performed": False,
    "respondents_removed": 0,
    "final_model_selected": False,
    "model_training_type": "unsupervised clustering",
    "status": "CLUSTERING_CANDIDATES_GENERATED_PENDING_REVIEW",
}

with open(
    OUTPUT_DIR / "325_stage2p_run_summary.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(summary, file, indent=4)

print("\nStage 2P completed.")
print(f"Outputs saved to: {OUTPUT_DIR}")

print("\nModel metrics:")
print(
    metrics_df[
        [
            "algorithm",
            "k",
            "silhouette_score",
            "calinski_harabasz_score",
            "davies_bouldin_score",
            "minimum_cluster_size",
            "minimum_cluster_percent",
            "converged",
        ]
    ].to_string(index=False)
)

print("\nK-Means stability:")
print(stability_df.to_string(index=False))
