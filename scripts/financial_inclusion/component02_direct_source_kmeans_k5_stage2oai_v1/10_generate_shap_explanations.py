"""Stage 10: generate SHAP only after independent acceptance of the new surrogate."""

from __future__ import annotations

import json

import pandas as pd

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


def generate_shap(path=VALIDATED_COHORT) -> dict[str, object]:
    frame = require_validated_cohort(path)
    summary_path = REPORT_DIR / "09_mlp_stratified_cv_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"New surrogate validation record is required: {summary_path}")
    cv_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        cv_summary.get("validation_status") != "VALIDATED"
        or cv_summary.get("research_version") != PIPELINE_NAME
        or cv_summary.get("score_contract_version") != SCORE_CONTRACT_VERSION
    ):
        raise ValueError("SHAP is blocked until the new surrogate passes independent validation.")
    model_path = MODEL_DIR / "mlp_k5_surrogate_research_candidate.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"New Stage 2O-AI v1 surrogate not found: {model_path}")
    import joblib
    import shap

    estimator = joblib.load(model_path)
    features = list(DIMENSION_FEATURES)
    X = frame[features].astype(float)
    background = shap.sample(X, min(50, len(X)), random_state=42)
    explain_rows = X.head(min(100, len(X)))
    explainer = shap.KernelExplainer(estimator.predict_proba, background)
    values = explainer.shap_values(explain_rows)
    result = {
        "research_version": PIPELINE_NAME,
        "score_contract_version": SCORE_CONTRACT_VERSION,
        "surrogate_version": PIPELINE_NAME,
        "validation_status": "VALIDATED_SURROGATE_SHAP",
        "features": features,
        "background_n": len(background),
        "explained_n": len(explain_rows),
        "shap_values": values,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "10_new_surrogate_shap.json").write_text(
        json.dumps(result, default=lambda value: value.tolist(), indent=2),
        encoding="utf-8",
    )
    return result


def main() -> None:
    generate_shap()
    print("Generated new-surrogate SHAP explanations.")


if __name__ == "__main__":
    main()
