"""Stage 8: assess candidate cluster stability and report interpretable profiles."""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.assessment import (
    DIMENSION_FEATURES,
)
from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.pipeline_common import (
    REPORT_DIR,
    VALIDATED_COHORT,
    require_validated_cohort,
)


def validate_stability(path=VALIDATED_COHORT) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = require_validated_cohort(path)
    dimensions = list(DIMENSION_FEATURES)
    X = StandardScaler().fit_transform(frame[dimensions].astype(float))
    stability_rows: list[dict[str, object]] = []
    profile_rows: list[dict[str, object]] = []
    for k in (4, 5):
        baseline = KMeans(n_clusters=k, n_init=50, random_state=42).fit_predict(X)
        for seed in (11, 23, 42, 101, 2025):
            labels = KMeans(n_clusters=k, n_init=50, random_state=seed).fit_predict(X)
            stability_rows.append(
                {
                    "k": k,
                    "seed": seed,
                    "adjusted_rand_vs_seed42": float(adjusted_rand_score(baseline, labels)),
                    "validation_status": "RESEARCH_DIAGNOSTIC_NOT_VALIDATED",
                }
            )
        for cluster in range(k):
            member = baseline == cluster
            row: dict[str, object] = {
                "k": k,
                "cluster": cluster,
                "respondents": int(member.sum()),
                "share_percent": float(member.mean() * 100),
            }
            row.update(
                {
                    f"{dimension}_mean": float(frame.loc[member, dimension].mean())
                    for dimension in dimensions
                }
            )
            profile_rows.append(row)
    stability = pd.DataFrame(stability_rows)
    profiles = pd.DataFrame(profile_rows)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stability.to_csv(REPORT_DIR / "08_cluster_stability.csv", index=False, encoding="utf-8-sig")
    profiles.to_csv(REPORT_DIR / "08_cluster_profiles.csv", index=False, encoding="utf-8-sig")
    return stability, profiles


def main() -> None:
    validate_stability()
    print("Validated stability and interpreted cluster profiles.")


if __name__ == "__main__":
    main()
