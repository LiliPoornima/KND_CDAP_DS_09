"""Stage 9: train a new stratified-CV MLP surrogate for the new k=5 research labels."""

from __future__ import annotations

import json

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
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


def train_surrogate(path=VALIDATED_COHORT) -> tuple[pd.DataFrame, dict[str, object]]:
    frame = require_validated_cohort(path)
    label_path = REPORT_DIR / "07_kmeans_candidate_assignments.csv"
    if not label_path.is_file():
        raise FileNotFoundError(f"New k=5 cluster labels are required: {label_path}")
    assignments = pd.read_csv(label_path, low_memory=False)
    if "respondent_id" not in assignments or "k5_label" not in assignments:
        raise ValueError("Fresh k=5 assignments must include respondent_id and k5_label.")
    if not assignments["respondent_id"].equals(frame["respondent_id"]):
        raise ValueError("K-means labels are not in the validated cohort respondent order.")
    labels = assignments["k5_label"]
    if len(labels) != len(frame):
        raise ValueError("Cluster labels do not match the validated cohort row count.")
    X = frame[list(DIMENSION_FEATURES)].astype(float)
    y = labels.astype(int)
    smallest_class = int(y.value_counts().min())
    folds = min(5, smallest_class)
    if folds < 2:
        raise ValueError("At least two rows per cluster are required for stratified CV.")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    metrics: list[dict[str, object]] = []
    for fold, (train_index, test_index) in enumerate(splitter.split(X, y), start=1):
        estimator = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(16, 8),
                max_iter=1000,
                early_stopping=True,
                random_state=42 + fold,
            ),
        )
        estimator.fit(X.iloc[train_index], y.iloc[train_index])
        predicted = estimator.predict(X.iloc[test_index])
        metrics.append(
            {
                "fold": fold,
                "accuracy": float(accuracy_score(y.iloc[test_index], predicted)),
                "balanced_accuracy": float(balanced_accuracy_score(y.iloc[test_index], predicted)),
                "macro_f1": float(f1_score(y.iloc[test_index], predicted, average="macro")),
                "test_n": len(test_index),
            }
        )
    summary: dict[str, object] = {
        "research_version": PIPELINE_NAME,
        "score_contract_version": SCORE_CONTRACT_VERSION,
        "target": "fresh_k5_kmeans_cluster_label",
        "cv_folds": folds,
        "fold_metrics": metrics,
        "validation_status": "AWAITING_INDEPENDENT_ACCEPTANCE",
        "acceptance_thresholds": None,
    }
    final_estimator = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=1000, early_stopping=True, random_state=2025),
    )
    final_estimator.fit(X, y)
    import joblib

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_estimator, MODEL_DIR / "mlp_k5_surrogate_research_candidate.joblib")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(REPORT_DIR / "09_mlp_stratified_cv.csv", index=False, encoding="utf-8-sig")
    (REPORT_DIR / "09_mlp_stratified_cv_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return pd.DataFrame(metrics), summary


def main() -> None:
    train_surrogate()
    print("Trained a new MLP surrogate with stratified cross-validation.")


if __name__ == "__main__":
    main()
