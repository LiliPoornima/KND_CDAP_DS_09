"""Shared paths and fail-closed input checks for the versioned research pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PIPELINE_NAME = "component02_direct_source_kmeans_k5_stage2oai_v1"
REPORT_DIR = ROOT / "outputs" / "financial_inclusion" / "reports" / "60_direct_source_kmeans_k5_stage2oai_v1"
SOURCE_REPORT_DIR = ROOT / "outputs" / "financial_inclusion" / "reports" / "59_stage2oai_validation"
RAW_FILE = ROOT / "data" / "financial_inclusion" / "raw" / "findex_microdata_2025_labelled_update112425.csv"
VALIDATED_COHORT = (
    ROOT / "data" / "financial_inclusion" / "research" / PIPELINE_NAME / "dimension_scores_candidate.csv"
)
VALIDATED_RESPONSES = (
    ROOT / "data" / "financial_inclusion" / "research" / PIPELINE_NAME / "route_validated_responses.csv"
)


class ResearchDataBlocked(RuntimeError):
    """Raised when a downstream model stage lacks route/source-complete data."""


def read_raw(columns: Iterable[str] | None = None) -> pd.DataFrame:
    if not RAW_FILE.is_file():
        raise FileNotFoundError(f"Global Findex labelled microdata not found: {RAW_FILE}")
    if columns is None:
        return pd.read_csv(RAW_FILE, low_memory=False)
    header = pd.read_csv(RAW_FILE, nrows=0).columns
    available = set(header)
    selected = [column for column in columns if column in available]
    return pd.read_csv(RAW_FILE, usecols=selected, low_memory=False)


def require_validated_cohort(path: Path = VALIDATED_COHORT) -> pd.DataFrame:
    if not path.is_file():
        raise ResearchDataBlocked(
            "No route-complete, source-verified Stage 2O-AI v1 research cohort exists. "
            f"Expected: {path}"
        )
    frame = pd.read_csv(path, low_memory=False)
    required = {
        "research_version",
        "score_contract_version",
        "source_route_validation_status",
        "respondent_id",
        "economy",
        "validated_dimension_scores",
        "Digital Connectivity",
        "Financial Access",
        "Digital Financial Usage",
        "Digital Safety",
        "Financial Resilience",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ResearchDataBlocked(
            f"Validated cohort schema is incomplete: {', '.join(missing)}"
        )
    from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.assessment import (
        SCORE_CONTRACT_VERSION,
    )

    if set(frame["research_version"].dropna()) != {PIPELINE_NAME}:
        raise ResearchDataBlocked("Cohort research_version does not match the new pipeline.")
    if set(frame["score_contract_version"].dropna()) != {SCORE_CONTRACT_VERSION}:
        raise ResearchDataBlocked("Cohort score_contract_version does not match the v1 scoring contract.")
    if frame["source_route_validation_status"].ne("VALIDATED").any():
        raise ResearchDataBlocked("Cohort contains records without validated source routing.")
    if not frame["validated_dimension_scores"].astype(bool).all():
        raise ResearchDataBlocked("Cohort contains unvalidated five-dimensional scores.")
    if frame[list(required.intersection({
        "Digital Connectivity",
        "Financial Access",
        "Digital Financial Usage",
        "Digital Safety",
        "Financial Resilience",
    }))].isna().any().any():
        raise ResearchDataBlocked("Cohort contains incomplete five-dimensional scores.")
    return frame


def require_score_candidate(path: Path = VALIDATED_COHORT) -> pd.DataFrame:
    if not path.is_file():
        raise ResearchDataBlocked(f"Dimension score candidate table not found: {path}")
    frame = pd.read_csv(path, low_memory=False)
    required = {
        "research_version",
        "score_contract_version",
        "source_route_validation_status",
        "respondent_id",
        "economy",
        "Digital Connectivity",
        "Financial Access",
        "Digital Financial Usage",
        "Digital Safety",
        "Financial Resilience",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ResearchDataBlocked(f"Score candidate table schema is incomplete: {', '.join(missing)}")
    from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.assessment import (
        DIMENSION_FEATURES,
        SCORE_CONTRACT_VERSION,
    )

    if set(frame["research_version"].dropna()) != {PIPELINE_NAME}:
        raise ResearchDataBlocked("Score candidate research_version does not match the new pipeline.")
    if set(frame["score_contract_version"].dropna()) != {SCORE_CONTRACT_VERSION}:
        raise ResearchDataBlocked("Score candidate score_contract_version does not match the v1 scoring contract.")
    if frame["source_route_validation_status"].ne("VALIDATED").any():
        raise ResearchDataBlocked("Score candidate table contains records without validated source routing.")
    for dimension in DIMENSION_FEATURES:
        values = frame[dimension].dropna()
        if not values.between(0.0, 1.0).all():
            raise ResearchDataBlocked(f"Score candidate contains out-of-range values for {dimension}.")
    return frame


def require_route_validated_responses(path: Path = VALIDATED_RESPONSES) -> pd.DataFrame:
    if not path.is_file():
        raise ResearchDataBlocked(
            "No response-state-complete and route-validated research file exists. "
            f"Expected: {path}"
        )
    frame = pd.read_csv(path, low_memory=False)
    from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.assessment import (
        QUESTION_CODE_DOMAINS,
    )

    required = {"research_version", "source_route_validation_status", "respondent_id", "economy"}
    required.update(f"{variable}__state" for variable in QUESTION_CODE_DOMAINS)
    required.update(f"{variable}__code" for variable in QUESTION_CODE_DOMAINS)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ResearchDataBlocked(
            f"Response-state table is incomplete: {', '.join(missing)}"
        )
    if set(frame["research_version"].dropna()) != {PIPELINE_NAME}:
        raise ResearchDataBlocked("Response table research_version does not match the new pipeline.")
    if frame["source_route_validation_status"].ne("VALIDATED").any():
        raise ResearchDataBlocked("Response table contains non-validated source routes.")
    return frame


def responses_from_row(row: pd.Series):
    from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.assessment import (
        QUESTION_CODE_DOMAINS,
        Response,
        ResponseState,
    )

    responses = {}
    for variable in QUESTION_CODE_DOMAINS:
        state_value = row[f"{variable}__state"]
        if pd.isna(state_value):
            raise ResearchDataBlocked(f"{variable} has no explicit response state.")
        state = ResponseState(str(state_value))
        raw_code = row[f"{variable}__code"]
        code = None if pd.isna(raw_code) else int(raw_code)
        responses[variable] = Response(state, code)
    return responses


def write_csv(frame: pd.DataFrame, name: str, directory: Path = REPORT_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / name
    frame.to_csv(destination, index=False, encoding="utf-8-sig")
    return destination
