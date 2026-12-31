from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.financial_inclusion.c02_stage2o_ah_reduced_feature_model_redesign import (  # noqa: E402
    EXCLUDED_VARIABLES,
    REVISED_DIMENSIONS,
    REVISED_MAPPING_OVERRIDES,
    REVISED_SCORED_VARIABLES,
    analyze_dataset,
    score_dimensions,
)
from scripts.financial_inclusion.c02_stage2o_t_customer_profile_pipeline import (  # noqa: E402
    BASE_MAPS,
    INPUT_VARIABLES,
    TRANSACTION_MAPS,
)


def _empty_mapping_frame(rows: int) -> pd.DataFrame:
    variables = set(BASE_MAPS) | set(TRANSACTION_MAPS)
    return pd.DataFrame({variable: [np.nan] * rows for variable in variables})


def test_revised_fin24b_mapping_follows_increasing_resilience_and_keeps_missing_unscored():
    frame = _empty_mapping_frame(3)
    frame["saved"] = [0, 0, np.nan]
    frame["fin24a"] = [3, 3, 3]
    frame["fin24b"] = [1, 4, 4]

    original = score_dimensions(frame, REVISED_DIMENSIONS)
    revised = score_dimensions(
        frame,
        REVISED_DIMENSIONS,
        mapping_overrides=REVISED_MAPPING_OVERRIDES,
    )

    assert original.loc[0, "financial_resilience__score"] > original.loc[1, "financial_resilience__score"]
    assert revised.loc[0, "financial_resilience__score"] < revised.loc[1, "financial_resilience__score"]
    assert revised.loc[2, "financial_resilience__score"] == 1.0
    assert revised.loc[2, "financial_resilience__valid_items"] == 2
    assert BASE_MAPS["fin24b"] == {1: 1.0, 2: 2 / 3, 3: 1 / 3, 4: 0.0}


def test_revised_score_requires_two_valid_items_without_imputation():
    frame = _empty_mapping_frame(2)
    frame["internet_use"] = [1, 1]
    frame["con9"] = [1, np.nan]
    frame["con12"] = [np.nan, np.nan]

    scores = score_dimensions(frame, REVISED_DIMENSIONS)

    assert scores.loc[0, "connectivity__valid_items"] == 2
    assert scores.loc[0, "connectivity__score"] == 1.0
    assert scores.loc[1, "connectivity__valid_items"] == 1
    assert pd.isna(scores.loc[1, "connectivity__score"])


@pytest.fixture(scope="module")
def labeled_analysis():
    source = ROOT / "data" / "financial_inclusion" / "raw" / "findex_microdata_2025_labelled_update112425.csv"
    required_routes = {"con24", "con25", "fin24", "fin32", "fin37", "fin38"}
    usecols = sorted(set(INPUT_VARIABLES) | required_routes | {"fin17a", "fin17b", "fin17c", "fin17f", "fin18"})
    frame = pd.read_csv(source, usecols=usecols, low_memory=False)
    return analyze_dataset(frame)


def test_labelled_data_supports_only_three_revised_dimensions(labeled_analysis):
    summary = labeled_analysis["summary"]

    assert summary["candidate_variable_count_excluding_wage_transfer"] == 17
    assert set(summary["excluded_variables"]) == EXCLUDED_VARIABLES
    assert not EXCLUDED_VARIABLES & REVISED_SCORED_VARIABLES
    assert summary["revised_scored_variable_count"] == 10
    assert summary["supported_dimensions"] == [
        "Digital Connectivity",
        "Digital Safety",
        "Financial Resilience",
    ]
    assert summary["not_feasible_dimensions"] == [
        "Financial Access",
        "Digital Financial Usage",
    ]
    assert summary["revised_three_dimension_complete_case_rows"] == 62924
    assert summary["saved_formula_source_item_observed_rows"] == 102954
    assert summary["saved_formula_source_item_or_mismatches_on_observed_label"] == 0
    assert summary["internet_source_formula_mismatches"] == 0
    assert len(labeled_analysis["variable_rows"]) == 19
