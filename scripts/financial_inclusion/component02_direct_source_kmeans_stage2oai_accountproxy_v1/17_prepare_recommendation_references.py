"""Stage 17: define new, explicitly unvalidated gap and recommendation references."""

from __future__ import annotations

import json

import pandas as pd

from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.pipeline_common import (
    DIMENSIONS,
    PIPELINE_NAME,
    REPORT_DIR,
    SCORE_CONTRACT_VERSION,
)


REFERENCE_TEXT = {
    "Digital Connectivity": (
        "Offer assisted discussion of device access, connectivity, and basic mobile use; "
        "do not assume that an absent survey response means no access."
    ),
    "Financial Access": (
        "Discuss account and debit-card options and eligibility. Treat account_fin only "
        "as the published Global Findex proxy, not as a direct FIN1 response."
    ),
    "Digital Financial Usage": (
        "Offer optional guided support for digital in-store payments, bill payments, "
        "or online purchases, without presuming product eligibility."
    ),
    "Digital Safety": (
        "Offer privacy-preserving device-lock and scam-awareness guidance; never request "
        "a PIN, password, or other credential."
    ),
    "Financial Resilience": (
        "Offer a customer-led discussion of saving and emergency planning; do not promise "
        "financial outcomes."
    ),
}


def prepare_references() -> pd.DataFrame:
    rows = []
    for dimension, indicators in DIMENSIONS.items():
        rows.append(
            {
                "research_version": PIPELINE_NAME,
                "score_contract_version": SCORE_CONTRACT_VERSION,
                "dimension": dimension,
                "source_indicators": ";".join(indicators),
                "gap_formula": "1 - validated dimension score",
                "prioritization_rule": (
                    "Candidate only: present the lowest-scoring dimensions; no cutoff or "
                    "clinical/credit threshold is defined."
                ),
                "candidate_action_reference": REFERENCE_TEXT[dimension],
                "evidence_status": "DRAFT_REQUIRES_FIELD_PILOT_AND_COMPLIANCE_REVIEW",
                "deployment_allowed": False,
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(
        REPORT_DIR / "17_recommendation_references_draft.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = {
        "research_version": PIPELINE_NAME,
        "score_contract_version": SCORE_CONTRACT_VERSION,
        "gap_definition": "1 - score, only when the dimension score is available.",
        "reference_count": len(rows),
        "reference_status": "DRAFT_NOT_VALIDATED",
        "old_recommendation_references_used": False,
        "live_recommendations_enabled": False,
    }
    (REPORT_DIR / "17_recommendation_reference_status.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    result = prepare_references()
    print(f"Stage 17 complete: {len(result)} versioned draft references; deployment disabled.")


if __name__ == "__main__":
    main()
