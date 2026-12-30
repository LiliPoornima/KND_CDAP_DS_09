"""Stage 11: validate new gap and recommendation references against v1 scoring."""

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
)


REFERENCE_FILE = REPORT_DIR / "11_recommendation_references_candidate.csv"


def validate_recommendation_references(path=REFERENCE_FILE) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            "No v1 recommendation reference exists. Do not import legacy references or invent gap thresholds; "
            f"prepare one after scoring validation: {path}"
        )
    frame = pd.read_csv(path, low_memory=False)
    required = {
        "research_version",
        "score_contract_version",
        "validation_status",
        "dimension",
        "gap_threshold",
        "recommendation_id",
        "recommendation_text",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Recommendation reference is missing columns: {', '.join(missing)}")
    if set(frame["research_version"]) != {PIPELINE_NAME}:
        raise ValueError("Recommendation reference has a different research version.")
    if set(frame["score_contract_version"]) != {SCORE_CONTRACT_VERSION}:
        raise ValueError("Recommendation reference has a different score contract.")
    if set(frame["validation_status"]) != {"VALIDATED"}:
        raise ValueError("Recommendation reference is not independently validated.")
    if set(frame["dimension"]) != set(DIMENSION_FEATURES):
        raise ValueError("Recommendation reference must cover all five dimensions.")
    if frame[["recommendation_id", "recommendation_text"]].isna().any().any():
        raise ValueError("Recommendation references must not contain empty recommendations.")
    summary = {
        "research_version": PIPELINE_NAME,
        "score_contract_version": SCORE_CONTRACT_VERSION,
        "reference_rows": len(frame),
        "dimensions": sorted(frame["dimension"].unique().tolist()),
        "validation_status": "VALIDATED",
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "11_recommendation_reference_validation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return frame


def main() -> None:
    validate_recommendation_references()
    print("Validated new-version recommendation references.")


if __name__ == "__main__":
    main()
