from __future__ import annotations

import pandas as pd
import pytest
from importlib import import_module

from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1 import (
    pipeline_common,
)
audit = import_module(
    "scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.19_cluster_coverage_profile_validity_audit"
)


def test_frozen_cohort_row_count_and_id_uniqueness() -> None:
    cohort = pipeline_common.require_dataset()
    assert len(cohort) == 44_116
    assert cohort["respondent_id"].notna().all()
    assert cohort["respondent_id"].is_unique


def test_existing_k4_assignments_merge_exactly_once() -> None:
    cohort = pipeline_common.require_dataset()
    assignments = pd.read_csv(audit.ASSIGNMENT_FILE, low_memory=False)
    joined = audit.merge_k4_assignments(cohort, assignments)
    assert len(joined) == len(cohort) == len(assignments)
    assert joined["respondent_id"].is_unique
    assert joined["k4_label"].nunique() == 4


def test_merge_rejects_duplicate_or_missing_assignment_ids() -> None:
    cohort = pd.DataFrame({"respondent_id": [1, 2]})
    assignments = pd.DataFrame({"respondent_id": [1, 1], "k4_label": [0, 1]})
    with pytest.raises(ValueError, match="duplicate respondent_id"):
        audit.merge_k4_assignments(cohort, assignments)

    assignments = pd.DataFrame({"respondent_id": [1, 3], "k4_label": [0, 1]})
    with pytest.raises(ValueError, match="Respondent ID merge is not exact"):
        audit.merge_k4_assignments(cohort, assignments)


def test_dimension_valid_counts_match_indicators_and_stay_in_range() -> None:
    cohort = pipeline_common.require_dataset()
    checked = audit.validate_coverage_columns(cohort)
    assert checked["total_valid_indicator_count"].between(0, 16).all()
    for dimension, count_column in audit.DIMENSION_COUNT_COLUMNS.items():
        assert checked[count_column].between(0, audit.DIMENSION_MAXIMA[dimension]).all()
        recomputed = checked[audit.INDICATOR_COLUMNS[dimension]].notna().sum(axis=1)
        assert checked[count_column].equals(recomputed.rename(count_column))


def test_dimension_valid_count_rejects_out_of_range() -> None:
    cohort = pipeline_common.require_dataset().iloc[:2].copy()
    column = audit.DIMENSION_COUNT_COLUMNS["Digital Connectivity"]
    cohort.loc[cohort.index[0], column] = 5
    with pytest.raises(ValueError, match="outside the valid range"):
        audit.validate_coverage_columns(cohort)
