"""Stage 18: audit the fresh pipeline artifacts and report implementation blockers."""

from __future__ import annotations

import json

import pandas as pd

from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.pipeline_common import (
    DIMENSIONS,
    PIPELINE_NAME,
    REPORT_DIR,
    SCORE_CONTRACT_VERSION,
    require_dataset,
)


def _read_json(name: str) -> dict[str, object]:
    path = REPORT_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Required prior-stage output is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_readiness() -> dict[str, object]:
    frame = require_dataset()
    stage12 = _read_json("12_dataset_summary.json")
    selection = _read_json("14_model_selection.json")
    mlp = _read_json("15_mlp_cv_summary.json")
    shap = _read_json("16_shap_metadata.json")
    recs = _read_json("17_recommendation_reference_status.json")
    kmeans = pd.read_csv(REPORT_DIR / "13_kmeans_k4_k5_comparison.csv")
    stability = pd.read_csv(REPORT_DIR / "14_cluster_stability_summary.csv")
    route_audit = pd.read_csv(REPORT_DIR / "12_route_source_audit.csv")
    expected_features = sum(len(values) for values in DIMENSIONS.values())

    if expected_features != 16:
        raise ValueError(f"Expected the fixed 16-item feature set, got {expected_features}.")
    if len(frame) != int(stage12["selected_rows"]):
        raise ValueError("Stage 12 row count changed after downstream processing.")
    if int(mlp["selected_k"]) != int(selection["selected_k_for_downstream_research"]):
        raise ValueError("MLP target cluster count does not match the selected K-Means solution.")
    if shap["score_contract_version"] != SCORE_CONTRACT_VERSION:
        raise ValueError("SHAP was not produced for the current score contract.")

    blockers = [
        {
            "blocker_id": "B01",
            "blocker": "account_fin is a proxy, not direct FIN1",
            "evidence": (
                "AD_2024.R constructs acc24fin from nine source columns. Those component "
                "responses are absent from the labelled CSV; the published output is available."
            ),
            "required_evidence_or_action": (
                "Either field-collect every required official source item and version its "
                "construct, or replace account_fin only through a separately approved design change."
            ),
            "status": "UNRESOLVED_FOR_DIRECT_FORM_COLLECTION",
        },
        {
            "blocker_id": "B02",
            "blocker": "FIN25E_2 / FIN26A / FIN26B route parents absent",
            "evidence": (
                "Official route is FIN1=Yes OR FIN2=Yes OR WP19480_R=Yes; FIN1 and direct "
                "WP19480_R are absent. Observed responses are retained but route eligibility "
                "cannot be reconstructed."
            ),
            "required_evidence_or_action": (
                "Obtain respondent-level FIN1 and WP19480_R plus the economy/wave route "
                "metadata; reconcile all observed responses without using WP19480_R_F."
            ),
            "status": "UNRESOLVED",
        },
        {
            "blocker_id": "B03",
            "blocker": "CON23 universe and economy coverage conflict",
            "evidence": (
                "The questionnaire identifies a total-sample item, while labelled raw "
                "CON23 is observed only among phone owners and in 75 economies."
            ),
            "required_evidence_or_action": (
                "Obtain the official raw universe/module map and clarification of the "
                "intended construct before harmonizing or fielding CON23."
            ),
            "status": "UNRESOLVED_SOURCE_CONFLICT",
        },
        {
            "blocker_id": "B04",
            "blocker": "Published saved construct is not route-state reproducible",
            "evidence": (
                "The labelled `saved` output is present, but full FIN17 parent states, "
                "direct WP19480_R and economy/wave M24 availability are not all present."
            ),
            "required_evidence_or_action": (
                "Collect route-complete FIN17A/B/C/F/FIN18 responses, WP19480_R, and the "
                "official M24 economy/wave map; compare derivation to the published field."
            ),
            "status": "UNRESOLVED_FOR_FIELD_REPRODUCTION",
        },
        {
            "blocker_id": "B05",
            "blocker": "FIN24A localized emergency amount",
            "evidence": (
                "The item uses a country-specific local amount; a single shillings wording "
                "is not valid across all 75 selected economies."
            ),
            "required_evidence_or_action": (
                "Bind every field response to the official country/language benchmark "
                "identifier and verify the equivalent threshold."
            ),
            "status": "UNRESOLVED_LOCALIZATION",
        },
        {
            "blocker_id": "B06",
            "blocker": "Score and cohort selection are candidate-only",
            "evidence": (
                "One valid item suffices per dimension; 44,116 of 144,090 respondents "
                "remain in the complete-score cohort, spanning 75 of 140 economies. "
                "This is not evidence of representativeness or construct validity."
            ),
            "required_evidence_or_action": (
                "Conduct response-process and measurement validation, assess selection "
                "bias and economy coverage, and run a representative field pilot."
            ),
            "status": "FIELD_PILOT_REQUIRED",
        },
        {
            "blocker_id": "B07",
            "blocker": "Training-to-form source contract differs for constructed inputs",
            "evidence": (
                "The research cohort uses published `saved` and `account_fin`; the API "
                "contract derives `saved` from complete source responses and requires "
                "provenance for account_fin. Equivalence has not been established."
            ),
            "required_evidence_or_action": (
                "Rebuild the training cohort from the same versioned form derivations "
                "or prove exact source equivalence before assigning live profiles."
            ),
            "status": "UNRESOLVED_CONTRACT_MISMATCH",
        },
        {
            "blocker_id": "B08",
            "blocker": "Candidate model, SHAP and recommendations lack external acceptance",
            "evidence": (
                "Clustering, resampling, stratified MLP CV, and SHAP were run only on "
                "this selected research cohort; draft recommendation references are not "
                "field- or compliance-validated."
            ),
            "required_evidence_or_action": (
                "Complete source resolution and field pilot; independently validate "
                "cluster stability, surrogate fidelity, SHAP behavior, fairness, and "
                "recommendation consistency."
            ),
            "status": "NOT_VALIDATED_FOR_DEPLOYMENT",
        },
    ]
    blockers_frame = pd.DataFrame(blockers)
    blockers_frame.to_csv(
        REPORT_DIR / "18_unresolved_blockers.csv", index=False, encoding="utf-8-sig"
    )

    result: dict[str, object] = {
        "research_version": PIPELINE_NAME,
        "score_contract_version": SCORE_CONTRACT_VERSION,
        "feature_indicators": expected_features,
        "cohort_rows": len(frame),
        "cohort_economies": int(frame["economycode"].nunique()),
        "source_population_rows": stage12["source_rows"],
        "source_population_economies": stage12["source_economies"],
        "selected_k": selection["selected_k_for_downstream_research"],
        "kmeans_metrics": kmeans.to_dict(orient="records"),
        "stability_metrics": stability.to_dict(orient="records"),
        "mlp_oof_accuracy": mlp["oof_accuracy"],
        "mlp_oof_macro_f1": mlp["oof_macro_f1"],
        "shap_explained_n": shap["explained_n"],
        "draft_recommendation_reference_count": recs["reference_count"],
        "route_audit_unresolved_rows": int(
            route_audit["verification_status"].isin(
                ["ROUTE_UNRESOLVED", "PUBLISHED_CONSTRUCT_ONLY"]
            ).sum()
        ),
        "old_model_or_shap_or_recommendation_artifacts_used": False,
        "candidate_research_pipeline_executed": True,
        "assessment_methodology_validated": False,
        "production_integration_ready": False,
        "overall_status": "RESEARCH_PIPELINE_EXECUTED; NOT_IMPLEMENTATION_READY",
        "unresolved_blocker_count": len(blockers),
    }
    (REPORT_DIR / "18_final_validation.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    report = [
        "# Stage 18 — Final research validation and readiness",
        "",
        f"- Pipeline: `{PIPELINE_NAME}`",
        f"- Scoring contract: `{SCORE_CONTRACT_VERSION}`",
        f"- Fixed feature count: {expected_features}",
        f"- Reproduced cohort: {len(frame):,} respondents in {frame['economycode'].nunique()} economies "
        f"(source population {stage12['source_rows']:,} in {stage12['source_economies']} economies).",
        f"- Exploratory K-Means choice: k={selection['selected_k_for_downstream_research']}.",
        f"- MLP out-of-fold accuracy: {mlp['oof_accuracy']:.4f}; macro-F1: {mlp['oof_macro_f1']:.4f}.",
        f"- SHAP: new surrogate only; {shap['explained_n']} respondents explained.",
        "- Old K-Means, MLP, SHAP backgrounds, dimension means, and recommendation references were not used.",
        "- Outcome: candidate pipeline ran, but this does not validate the five-dimensional assessment or authorize production profiles.",
        "",
        "## Decision",
        "",
        "**Not implementation-ready.** The exact 44,116-row target cohort is reproduced, and all requested research stages ran on the Stage 12 output. However, unresolved historical route parents, published-construct-to-form equivalence, CON23 universe, cross-economy FIN24A localization, selected-cohort bias, and field validation prevent claims of a validated model or deployable recommendations.",
        "",
        "See `18_unresolved_blockers.csv` for each blocker and the precise evidence required.",
        "",
        "## Research-only interpretations",
        "",
        "- Scores are unweighted means of substantively mapped available items; no imputation is used.",
        "- Each dimension may contain only one valid indicator. Indicator-count columns must accompany any score interpretation.",
        "- The cohort is selected by availability and minimum-item completion; it is not a representative population sample.",
        "- K-Means selection and MLP performance are exploratory measurements on one derived cohort. Cluster labels are not independently validated customer types.",
        "- SHAP describes the new surrogate's class probabilities; it is not causal or a direct explanation of the K-Means objective.",
        "- Gap and recommendation references are draft-only and disabled for deployment.",
    ]
    (REPORT_DIR / "18_implementation_readiness_report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    result = validate_readiness()
    print(
        f"Stage 18: {result['overall_status']} "
        f"({result['unresolved_blocker_count']} unresolved blockers)."
    )


if __name__ == "__main__":
    main()
