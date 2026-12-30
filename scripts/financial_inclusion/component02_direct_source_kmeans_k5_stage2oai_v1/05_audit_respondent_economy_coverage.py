"""Stage 5: report respondent and economy coverage without treating skips as No."""

from __future__ import annotations

import pandas as pd

from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.assessment import (
    DIMENSION_FEATURES,
)
from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.pipeline_common import (
    REPORT_DIR,
    VALIDATED_COHORT,
    require_score_candidate,
)


def audit_coverage(path=VALIDATED_COHORT) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = require_score_candidate(path)
    score_columns = list(DIMENSION_FEATURES)
    respondent = pd.DataFrame(
        {
            "respondents": [len(frame)],
            **{
                f"{dimension}_valid_n": [int(frame[dimension].notna().sum())]
                for dimension in score_columns
            },
            **{
                f"{dimension}_missing_percent": [
                    round(float(frame[dimension].isna().mean() * 100), 4)
                ]
                for dimension in score_columns
            },
        }
    )
    economy = frame.groupby("economy", dropna=False).agg(
        respondents=("respondent_id", "size"),
        **{
            f"{dimension}_valid_n": (dimension, lambda values: int(values.notna().sum()))
            for dimension in score_columns
        },
    ).reset_index()
    for dimension in score_columns:
        economy[f"{dimension}_coverage_percent"] = (
            economy[f"{dimension}_valid_n"] / economy["respondents"] * 100
        ).round(4)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    respondent.to_csv(REPORT_DIR / "05_respondent_coverage.csv", index=False, encoding="utf-8-sig")
    economy.to_csv(REPORT_DIR / "05_economy_coverage.csv", index=False, encoding="utf-8-sig")
    return respondent, economy


def main() -> None:
    audit_coverage()
    print("Audited respondent and economy coverage.")


if __name__ == "__main__":
    main()
