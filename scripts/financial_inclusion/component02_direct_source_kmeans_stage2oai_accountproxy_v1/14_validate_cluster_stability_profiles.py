"""Stage 14: assess resampling stability and describe candidate cluster profiles."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.pipeline_common import (
    DIMENSIONS,
    MODEL_DIR,
    PIPELINE_NAME,
    REPORT_DIR,
    SCORE_CONTRACT_VERSION,
    require_dataset,
)


def validate_profiles(repeats: int = 10, sample_fraction: float = 0.8) -> dict[str, object]:
    frame = require_dataset()
    features = list(DIMENSIONS)
    X = frame[features].astype(float)
    assignment_path = REPORT_DIR / "13_kmeans_candidate_assignments.csv"
    comparison_path = REPORT_DIR / "13_kmeans_k4_k5_comparison.csv"
    if not assignment_path.is_file() or not comparison_path.is_file():
        raise FileNotFoundError("Run Stage 13 before Stage 14.")
    assignments = pd.read_csv(assignment_path, low_memory=False)
    if not assignments["respondent_id"].equals(frame["respondent_id"]):
        raise ValueError("Stage 13 assignments do not match Stage 12 respondent order.")
    comparison = pd.read_csv(comparison_path)

    stability_rows: list[dict[str, object]] = []
    profile_rows: list[dict[str, object]] = []
    for k in (4, 5):
        column = f"k{k}_label"
        baseline = assignments[column].astype(int).to_numpy()
        model_path = MODEL_DIR / f"kmeans_k{k}_candidate.joblib"
        if not model_path.is_file():
            raise FileNotFoundError(f"Fresh k={k} model missing: {model_path}")
        model = joblib.load(model_path)
        if model.n_clusters != k:
            raise ValueError(f"Stage 13 k={k} model metadata does not match.")

        for cluster in sorted(np.unique(baseline)):
            selected = frame.loc[baseline == cluster, features]
            row: dict[str, object] = {
                "k": k,
                "cluster_id": int(cluster),
                "respondent_n": len(selected),
                "respondent_pct": 100.0 * len(selected) / len(frame),
            }
            for feature in features:
                row[f"mean_{feature}"] = float(selected[feature].mean())
                row[f"median_{feature}"] = float(selected[feature].median())
            profile_rows.append(row)

        for repeat in range(repeats):
            sample = frame.sample(
                frac=sample_fraction,
                random_state=5000 + 100 * k + repeat,
            )
            sample_X = sample[features].astype(float)
            sample_model = KMeans(
                n_clusters=k,
                n_init=5,
                random_state=8000 + 100 * k + repeat,
                max_iter=300,
            ).fit(sample_X)
            predicted_all = sample_model.predict(X)
            stability_rows.append(
                {
                    "k": k,
                    "repeat": repeat + 1,
                    "sample_fraction": sample_fraction,
                    "sample_n": len(sample),
                    "adjusted_rand_index_vs_full_fit": float(
                        adjusted_rand_score(baseline, predicted_all)
                    ),
                    "minimum_cluster_pct_in_resample_model": float(
                        100
                        * min(np.bincount(sample_model.labels_))
                        / len(sample_model.labels_)
                    ),
                }
            )

    stability = pd.DataFrame(stability_rows)
    profiles = pd.DataFrame(profile_rows)
    summary = (
        stability.groupby("k")["adjusted_rand_index_vs_full_fit"]
        .agg(["median", "mean", "std", "min", "max"])
        .reset_index()
    )
    summary = summary.merge(
        comparison[["k", "silhouette_sample", "smallest_cluster_pct"]],
        on="k",
        how="left",
        validate="one_to_one",
    )
    # Deterministic research selection: median resampling ARI, then silhouette,
    # then prefer the less complex solution on an exact tie.
    ranked = summary.sort_values(
        ["median", "silhouette_sample", "k"],
        ascending=[False, False, True],
    )
    selected_k = int(ranked.iloc[0]["k"])
    stability.to_csv(REPORT_DIR / "14_cluster_stability_runs.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(REPORT_DIR / "14_cluster_stability_summary.csv", index=False, encoding="utf-8-sig")
    profiles.to_csv(REPORT_DIR / "14_cluster_profiles.csv", index=False, encoding="utf-8-sig")
    selection = {
        "research_version": PIPELINE_NAME,
        "score_contract_version": SCORE_CONTRACT_VERSION,
        "selected_k_for_downstream_research": selected_k,
        "selection_rule": (
            "Highest median adjusted Rand index over ten 80% resamples; tie-break by "
            "higher sample silhouette, then smaller k. Exploratory selection only."
        ),
        "stability_repeats": repeats,
        "resample_fraction": sample_fraction,
        "validation_status": "EXPLORATORY_CANDIDATE_NOT_EXTERNAL_VALIDATION",
    }
    (REPORT_DIR / "14_model_selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )
    return selection


def main() -> None:
    result = validate_profiles()
    print(
        "Stage 14 complete: "
        f"k={result['selected_k_for_downstream_research']} selected for exploratory downstream stages."
    )


if __name__ == "__main__":
    main()
