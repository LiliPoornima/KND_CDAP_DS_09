"""Stage 13: compare fresh k=4 and k=5 K-Means candidates."""

from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.pipeline_common import (
    DIMENSIONS,
    MODEL_DIR,
    PIPELINE_NAME,
    REPORT_DIR,
    SCORE_CONTRACT_VERSION,
    require_dataset,
)


def compare_models() -> pd.DataFrame:
    frame = require_dataset()
    features = list(DIMENSIONS)
    X = frame[features].astype(float)
    rows: list[dict[str, object]] = []
    assignments = frame[["respondent_id", "economy", "economycode"]].copy()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    for k in (4, 5):
        model = KMeans(n_clusters=k, n_init=20, random_state=42, max_iter=500)
        labels = model.fit_predict(X)
        counts = pd.Series(labels).value_counts().sort_index()
        silhouette_n = min(10_000, len(X))
        rows.append(
            {
                "research_version": PIPELINE_NAME,
                "score_contract_version": SCORE_CONTRACT_VERSION,
                "k": k,
                "n": len(X),
                "inertia": float(model.inertia_),
                "silhouette_sample": float(
                    silhouette_score(
                        X,
                        labels,
                        sample_size=silhouette_n,
                        random_state=42,
                    )
                ),
                "silhouette_sample_n": silhouette_n,
                "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
                "davies_bouldin": float(davies_bouldin_score(X, labels)),
                "smallest_cluster_n": int(counts.min()),
                "smallest_cluster_pct": float(100 * counts.min() / len(X)),
                "largest_cluster_n": int(counts.max()),
                "cluster_counts_json": json.dumps(
                    {str(key): int(value) for key, value in counts.items()},
                    sort_keys=True,
                ),
                "input_scaling": "none; five scores share the prescribed [0,1] range",
            }
        )
        assignments[f"k{k}_label"] = labels.astype(int)
        joblib.dump(model, MODEL_DIR / f"kmeans_k{k}_candidate.joblib")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(REPORT_DIR / "13_kmeans_k4_k5_comparison.csv", index=False, encoding="utf-8-sig")
    assignments.to_csv(
        REPORT_DIR / "13_kmeans_candidate_assignments.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return metrics


def main() -> None:
    result = compare_models()
    print(result[["k", "silhouette_sample", "calinski_harabasz", "davies_bouldin"]].to_string(index=False))


if __name__ == "__main__":
    main()
