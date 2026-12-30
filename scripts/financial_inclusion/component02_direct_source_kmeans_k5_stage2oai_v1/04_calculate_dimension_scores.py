"""Stage 4: calculate the five candidate dimension scores from validated responses."""

from __future__ import annotations

import pandas as pd

from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.assessment import (
    DIMENSION_FEATURES,
    SCORE_CONTRACT_VERSION,
    compute_dimension_scores,
)
from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.pipeline_common import (
    PIPELINE_NAME,
    REPORT_DIR,
    VALIDATED_RESPONSES,
    require_route_validated_responses,
    responses_from_row,
)


def calculate_scores(responses_path=None) -> pd.DataFrame:
    response_frame = require_route_validated_responses(
        responses_path if responses_path is not None else VALIDATED_RESPONSES
    )
    records: list[dict[str, object]] = []
    for _, row in response_frame.iterrows():
        scores, statuses, counts = compute_dimension_scores(responses_from_row(row))
        result: dict[str, object] = {
            "respondent_id": row["respondent_id"],
            "economy": row["economy"],
            "research_version": PIPELINE_NAME,
            "score_contract_version": SCORE_CONTRACT_VERSION,
            "source_route_validation_status": "VALIDATED",
            **scores,
            "validated_dimension_scores": all(value is not None for value in scores.values()),
        }
        for dimension in DIMENSION_FEATURES:
            result[f"{dimension}__status"] = statuses[dimension]
            result[f"{dimension}__valid_indicator_count"] = counts[dimension]
        records.append(result)
    output = pd.DataFrame(records)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output.to_csv(REPORT_DIR / "04_dimension_scores.csv", index=False, encoding="utf-8-sig")
    VALIDATED_COHORT.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(VALIDATED_COHORT, index=False, encoding="utf-8-sig")
    return output


def main() -> None:
    calculate_scores()
    print("Calculated candidate dimension scores.")


if __name__ == "__main__":
    main()
