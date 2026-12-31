"""Stage 3: construct only route-validated features from explicit source-state records."""

from __future__ import annotations

import pandas as pd

from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.pipeline_common import (
    PIPELINE_NAME,
    REPORT_DIR,
    VALIDATED_RESPONSES,
    require_route_validated_responses,
    responses_from_row,
)
from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.assessment import (
    derive_internet_use,
    derive_saved,
    validate_routing,
)


def construct_features(path=VALIDATED_RESPONSES) -> pd.DataFrame:
    frame = require_route_validated_responses(path)
    output = frame.copy()
    for index, row in frame.iterrows():
        responses = responses_from_row(row)
        issues = validate_routing(responses)
        if issues:
            first = issues[0]
            raise ValueError(
                f"Respondent {row['respondent_id']} has an invalid route "
                f"({first.code}: {first.variable})."
            )
        output.at[index, "internet_use"] = derive_internet_use(responses)
        output.at[index, "saved"] = derive_saved(responses)
    output["research_version"] = PIPELINE_NAME
    output["source_route_validation_status"] = "VALIDATED"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    destination = REPORT_DIR / "03_constructed_features.csv"
    output.to_csv(destination, index=False, encoding="utf-8-sig")
    return output


def main() -> None:
    construct_features()
    print("Constructed route-validated features.")


if __name__ == "__main__":
    main()
