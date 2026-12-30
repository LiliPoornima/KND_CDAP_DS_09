"""Stage 16: explain only the new, cross-validated MLP surrogate with SHAP."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import shap

from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.pipeline_common import (
    DIMENSIONS,
    MODEL_DIR,
    PIPELINE_NAME,
    REPORT_DIR,
    SCORE_CONTRACT_VERSION,
    require_dataset,
)


def explain_surrogate(background_n: int = 100, explanation_n: int = 200) -> dict[str, object]:
    frame = require_dataset()
    selection_path = REPORT_DIR / "14_model_selection.json"
    cv_path = REPORT_DIR / "15_mlp_cv_summary.json"
    if not selection_path.is_file() or not cv_path.is_file():
        raise FileNotFoundError("Run Stages 14 and 15 before Stage 16.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    cv_summary = json.loads(cv_path.read_text(encoding="utf-8"))
    selected_k = int(selection["selected_k_for_downstream_research"])
    if int(cv_summary["selected_k"]) != selected_k:
        raise ValueError("SHAP target does not match the current selected cluster solution.")
    model_path = MODEL_DIR / f"mlp_k{selected_k}_surrogate_candidate.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"New MLP surrogate is missing: {model_path}")
    model = joblib.load(model_path)
    features = list(DIMENSIONS)
    X = frame[features].astype(float)
    background = X.sample(n=min(background_n, len(X)), random_state=2025)
    evaluation = X.sample(n=min(explanation_n, len(X)), random_state=2026)
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.Explainer(
        model.predict_proba,
        masker,
        algorithm="permutation",
        seed=42,
    )
    explanation = explainer(
        evaluation,
        max_evals=2 * len(features) + 1,
        silent=True,
    )
    values = np.asarray(explanation.values)
    if values.ndim == 2:
        values = values[:, :, np.newaxis]
    if values.ndim != 3 or values.shape[1] != len(features):
        raise ValueError(f"Unexpected SHAP array shape: {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("SHAP output contains non-finite values.")

    classes = list(model[-1].classes_)
    if values.shape[2] != len(classes):
        raise ValueError("SHAP output class axis does not match MLP classes.")
    summary_rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []
    for class_position, cluster_id in enumerate(classes):
        for feature_position, feature in enumerate(features):
            feature_values = values[:, feature_position, class_position]
            summary_rows.append(
                {
                    "target_cluster": int(cluster_id),
                    "feature": feature,
                    "mean_abs_shap_probability": float(np.mean(np.abs(feature_values))),
                    "mean_signed_shap_probability": float(np.mean(feature_values)),
                    "n_explained": values.shape[0],
                }
            )
            for row_position, row_index in enumerate(evaluation.index):
                detail_rows.append(
                    {
                        "respondent_id": frame.loc[row_index, "respondent_id"],
                        "target_cluster": int(cluster_id),
                        "feature": feature,
                        "shap_probability_contribution": float(
                            values[row_position, feature_position, class_position]
                        ),
                    }
                )

    metadata = {
        "research_version": PIPELINE_NAME,
        "score_contract_version": SCORE_CONTRACT_VERSION,
        "selected_k": selected_k,
        "explained_model": f"mlp_k{selected_k}_surrogate_candidate.joblib",
        "method": "SHAP PermutationExplainer",
        "explained_output": "class probability",
        "background_n": len(background),
        "explained_n": len(evaluation),
        "features": features,
        "classes": [int(value) for value in classes],
        "validation_status": "RESEARCH_EXPLANATION; MODEL_ACCEPTANCE_PENDING",
        "legacy_shap_assets_used": False,
    }
    pd.DataFrame(summary_rows).to_csv(
        REPORT_DIR / "16_shap_global_summary.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(detail_rows).to_csv(
        REPORT_DIR / "16_shap_local_contributions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (REPORT_DIR / "16_shap_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> None:
    result = explain_surrogate()
    print(
        f"Stage 16 complete: generated SHAP for {result['explained_n']} rows, "
        f"{len(result['classes'])} target clusters."
    )


if __name__ == "__main__":
    main()
