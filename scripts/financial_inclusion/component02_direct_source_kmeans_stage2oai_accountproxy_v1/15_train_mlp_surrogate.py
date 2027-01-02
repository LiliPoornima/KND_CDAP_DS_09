"""Stage 15: train and cross-validate an MLP surrogate for the selected fresh clusters."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.pipeline_common import (
    DIMENSIONS,
    MODEL_DIR,
    PIPELINE_NAME,
    REPORT_DIR,
    SCORE_CONTRACT_VERSION,
    require_dataset,
)


def _new_estimator(seed: int):
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(32, 16),
            alpha=0.001,
            max_iter=700,
            early_stopping=True,
            n_iter_no_change=20,
            random_state=seed,
        ),
    )


def train_surrogate() -> dict[str, object]:
    frame = require_dataset()
    selection_path = REPORT_DIR / "14_model_selection.json"
    assignment_path = REPORT_DIR / "13_kmeans_candidate_assignments.csv"
    if not selection_path.is_file() or not assignment_path.is_file():
        raise FileNotFoundError("Run Stages 13 and 14 before Stage 15.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected_k = int(selection["selected_k_for_downstream_research"])
    labels_frame = pd.read_csv(assignment_path, low_memory=False)
    if not labels_frame["respondent_id"].equals(frame["respondent_id"]):
        raise ValueError("Fresh cluster labels are not aligned to the Stage 12 cohort.")
    y = labels_frame[f"k{selected_k}_label"].astype(int)
    X = frame[list(DIMENSIONS)].astype(float)
    if y.nunique() != selected_k:
        raise ValueError("Selected cluster labels do not contain every expected class.")
    if int(y.value_counts().min()) < 5:
        raise ValueError("Stratified five-fold CV requires at least five cases per class.")

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_rows: list[dict[str, object]] = []
    oof_predictions = np.full(len(X), -1, dtype=int)
    for fold, (train_index, test_index) in enumerate(splitter.split(X, y), start=1):
        estimator = _new_estimator(42 + fold)
        estimator.fit(X.iloc[train_index], y.iloc[train_index])
        predicted = estimator.predict(X.iloc[test_index])
        oof_predictions[test_index] = predicted
        fold_rows.append(
            {
                "fold": fold,
                "accuracy": float(accuracy_score(y.iloc[test_index], predicted)),
                "balanced_accuracy": float(
                    balanced_accuracy_score(y.iloc[test_index], predicted)
                ),
                "macro_f1": float(
                    f1_score(y.iloc[test_index], predicted, average="macro")
                ),
                "train_n": len(train_index),
                "test_n": len(test_index),
            }
        )
    if (oof_predictions < 0).any():
        raise RuntimeError("Cross-validation did not produce an out-of-fold prediction for every row.")

    final_model = _new_estimator(2025)
    final_model.fit(X, y)
    cv_summary: dict[str, object] = {
        "research_version": PIPELINE_NAME,
        "score_contract_version": SCORE_CONTRACT_VERSION,
        "selected_k": selected_k,
        "target": "fresh K-Means cluster labels",
        "feature_names": list(DIMENSIONS),
        "cv_folds": 5,
        "fold_metrics": fold_rows,
        "oof_accuracy": float(accuracy_score(y, oof_predictions)),
        "oof_balanced_accuracy": float(
            balanced_accuracy_score(y, oof_predictions)
        ),
        "oof_macro_f1": float(f1_score(y, oof_predictions, average="macro")),
        "oof_predictions_generated_for_all_rows": True,
        "validation_status": "STRATIFIED_CV_MEASURED; INDEPENDENT_ACCEPTANCE_PENDING",
        "cluster_target_is_unsupervised": True,
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_DIR / f"mlp_k{selected_k}_surrogate_candidate.joblib")
    pd.DataFrame(fold_rows).to_csv(
        REPORT_DIR / "15_mlp_stratified_cv.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(
        {
            "respondent_id": frame["respondent_id"],
            "observed_cluster": y,
            "oof_predicted_cluster": oof_predictions,
        }
    ).to_csv(REPORT_DIR / "15_mlp_oof_predictions.csv", index=False, encoding="utf-8-sig")
    (REPORT_DIR / "15_mlp_cv_summary.json").write_text(
        json.dumps(cv_summary, indent=2), encoding="utf-8"
    )
    return cv_summary


def main() -> None:
    result = train_surrogate()
    print(
        "Stage 15 complete: "
        f"OOF accuracy={result['oof_accuracy']:.4f}, "
        f"macro-F1={result['oof_macro_f1']:.4f}."
    )


if __name__ == "__main__":
    main()
