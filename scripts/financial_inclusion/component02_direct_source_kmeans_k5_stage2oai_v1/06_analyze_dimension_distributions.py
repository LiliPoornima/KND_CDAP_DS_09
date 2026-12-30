"""Stage 6: summarize dimension distributions and inter-dimension correlations."""

from __future__ import annotations

import pandas as pd

from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.assessment import (
    DIMENSION_FEATURES,
)
from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.pipeline_common import (
    REPORT_DIR,
    VALIDATED_COHORT,
    require_validated_cohort,
)


def analyze_distributions(path=VALIDATED_COHORT) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = require_validated_cohort(path)
    dimensions = list(DIMENSION_FEATURES)
    distribution = frame[dimensions].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).T.reset_index()
    distribution = distribution.rename(columns={"index": "dimension"})
    correlations = frame[dimensions].corr(method="pearson").rename_axis("dimension").reset_index()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    distribution.to_csv(REPORT_DIR / "06_dimension_distributions.csv", index=False, encoding="utf-8-sig")
    correlations.to_csv(REPORT_DIR / "06_dimension_correlations.csv", index=False, encoding="utf-8-sig")
    return distribution, correlations


def main() -> None:
    analyze_distributions()
    print("Analyzed candidate dimension distributions and correlations.")


if __name__ == "__main__":
    main()
