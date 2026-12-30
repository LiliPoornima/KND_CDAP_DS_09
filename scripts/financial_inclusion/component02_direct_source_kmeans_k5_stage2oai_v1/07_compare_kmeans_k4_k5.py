"""Stage 7: compare fresh k=4 and k=5 K-Means fits on the new score contract."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.assessment import (
    DIMENSION_FEATURES,
    SCORE_CONTRACT_VERSION,
)
from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.pipeline_common import (
    PIPELINE_NAME,
    REPORT_DIR,
    ROOT,
    VALIDATED_COHORT,
    require_validated_cohort,
)


MODEL_DIR = ROOT / "data" / "financial_inclusion" / "research" / PIPELINE_NAME / "models"
DIMENSIONS = list(DIMENSION_FEATURES)


def compare_kmeans(path=VALIDATED_COHORT) -> pd.DataFrame:
    frame = require_validated_cohort(path)
    X = frame[DIMENSIONS].astype(float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    rows: list[dict[str, object]] = []
    assignments = pd.DataFrame({"respondent_id": frame["respondent_id"]})
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(scaler, MODEL_DIR / "score_standard_scaler_research_candidate.joblib")
    for k in (4, 5):
        model = KMeans(n_clusters=k, n_init=50, random_state=42)
        labels = model.fit_predict(X_scaled)
        assignments[f"k{k}_label"] = labels
        rows.append(
            {
                "research_version": PIPELINE_NAME,
                "score_contract_version": SCORE_CONTRACT_VERSION,
                "k": k,
                "n": len(X),
                "silhouette": float(silhouette_score(X_scaled, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
                "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
                "cluster_sizes": json.dumps(pd.Series(labels).value_counts().sort_index().to_dict()),
                "validation_status": "RESEARCH_CANDIDATE_NOT_VALIDATED",
            }
        )
        joblib.dump(model, MODEL_DIR / f"kmeans_k{k}_research_candidate.joblib")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(REPORT_DIR / "07_kmeans_k4_k5_comparison.csv", index=False, encoding="utf-8-sig")
    assignments.to_csv(REPORT_DIR / "07_kmeans_candidate_assignments.csv", index=False, encoding="utf-8-sig")
    (MODEL_DIR / "comparison_manifest.json").write_text(
        json.dumps(
            {
                "research_version": PIPELINE_NAME,
                "score_contract_version": SCORE_CONTRACT_VERSION,
                "validation_status": "RESEARCH_CANDIDATE_NOT_VALIDATED",
                "source_data_hash": __import__("hashlib").sha256(
                    frame.to_csv(index=False).encode("utf-8")
                ).hexdigest(),
                "scaling": "StandardScaler fit on the new five-score cohort",
                "k_values": [4, 5],
                "random_state": 42,
                "n_init": 50,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return result


def main() -> None:
    compare_kmeans()
    print("Compared new k=4 and k=5 K-Means candidates.")


if __name__ == "__main__":
    main()
