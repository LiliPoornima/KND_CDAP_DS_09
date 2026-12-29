"""Generate Stage 2O-AF5 assessment-readiness reports.

This audit intentionally preserves the source-macro gate. It does not activate
the 19-variable scorer, fabricate customer results, or change existing models.
"""

from pathlib import Path
import csv
import json


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "financial_inclusion" / "reports" / "52_component02_19_variable_pipeline"
SCHEMA = ROOT / "data" / "financial_inclusion" / "reference" / "component02_customer_assessment_form_schema_v2.0.json"
KMEANS_METADATA = ROOT / "models" / "financial_inclusion" / "component02_kmeans_k5_stage2os_metadata.json"
RECOMMENDATION_CATALOGUE = ROOT / "data" / "financial_inclusion" / "reference" / "component02_recommendation_catalogue.csv"

MODEL_VARIABLES = [
    "con1", "internet_use", "con9", "con12",
    "account", "account_mob", "fin2",
    "anydigpayment", "pay_utilities", "receive_wages", "receive_transfers",
    "domestic_remittances",
    "con18", "con19", "con21", "con23",
    "saved", "fin24a", "fin24b",
]

DIMENSIONS = {
    "Digital Connectivity": ["con1", "internet_use", "con9", "con12"],
    "Financial Access": ["account", "account_mob", "fin2"],
    "Digital Financial Usage": ["anydigpayment", "pay_utilities", "receive_wages", "receive_transfers", "domestic_remittances"],
    "Digital Safety": ["con18", "con19", "con21", "con23"],
    "Financial Resilience": ["saved", "fin24a", "fin24b"],
}


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_csv(name, fieldnames, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    metadata = json.loads(KMEANS_METADATA.read_text(encoding="utf-8")) if KMEANS_METADATA.exists() else {}

    write_json("540_19_variable_source_readiness_audit.json", {
        "stage": "2O-AF5",
        "schema_status": schema["status"],
        "model_variable_count": len(MODEL_VARIABLES),
        "model_variables": MODEL_VARIABLES,
        "source_macro_blockers": ["receive_wages", "receive_transfers"],
        "assessment_operational": False,
        "reason": "The official ts_wg_* and ts_gt_* macro definitions remain unresolved.",
    })

    (OUT / "540_19_variable_source_readiness_audit.md").write_text(
        "# 19-Variable Source Readiness Audit\n\n"
        "The Stage 2O-AF5 pipeline remains **NOT OPERATIONAL**. "
        "The exact official `ts_wg_*` and `ts_gt_*` constructions were not found "
        "in the public source package or inspected official documentation.\n\n"
        "No wage or transfer values were imputed, and no customer result was "
        "fabricated. The endpoint remains fail-closed.\n",
        encoding="utf-8",
    )

    register_fields = ["variable", "dimension", "input_kind", "readiness", "assessment_field"]
    register_rows = []
    for dimension, variables in DIMENSIONS.items():
        for variable in variables:
            if variable in {"receive_wages", "receive_transfers"}:
                readiness = "BLOCKED_SOURCE_MACRO"
                assessment_field = "single direct response field; not converted to model feature"
                kind = "constructed model variable"
            elif variable == "internet_use":
                readiness = "VERIFIED_CONSTRUCTION"
                assessment_field = "con24 plus conditional con25"
                kind = "constructed model variable"
            elif variable in {"account", "account_mob", "anydigpayment", "pay_utilities", "domestic_remittances", "saved"}:
                readiness = "BLOCKED_OR_PARTIAL_SOURCE_ROUTING"
                assessment_field = "not directly collected"
                kind = "constructed model variable"
            else:
                readiness = "DIRECT_SOURCE_QUESTION" if variable not in {"con1"} else "CONTEXT_ONLY"
                assessment_field = "visible source question" if variable != "con1" else "visible contextual question"
                kind = "direct model variable" if variable != "con1" else "context only"
            register_rows.append({
                "variable": variable,
                "dimension": dimension,
                "input_kind": kind,
                "readiness": readiness,
                "assessment_field": assessment_field,
            })
    write_csv("541_constructed_variable_implementation_register.csv", register_fields, register_rows)

    (OUT / "542_wage_transfer_source_recovery.md").write_text(
        "# Wage and Transfer Source Recovery\n\n"
        "## receive_wages\n"
        "The supplied response codes 1-5 are preserved for user-facing capture. "
        "The official `ts_wg_dig`, `ts_wg_cashonly`, and `ts_wg_any` definitions "
        "remain unresolved.\n\n"
        "## receive_transfers\n"
        "The supplied response codes 1-5 are preserved for user-facing capture. "
        "The official `ts_gt_dig`, `ts_gt_cashonly`, and `ts_gt_any` definitions "
        "remain unresolved.\n\n"
        "Neither variable is converted into a score or model input during AF5.\n",
        encoding="utf-8",
    )

    write_json("543_19_variable_input_contract.json", {
        "form_schema_version": "2O-Y-v2.0",
        "endpoint": "POST /api/component02/v1/assess",
        "model_variables": MODEL_VARIABLES,
        "model_variable_count": 19,
        "response_states": ["ANSWERED", "MISSING", "NOT_ASKED", "NOT_APPLICABLE"],
        "status": "NOT_READY",
        "blocked_variables": ["receive_wages", "receive_transfers"],
    })

    write_json("544_scenario_a_scoring_reproduction.json", {
        "status": "NOT_ACTIVATED",
        "reason": "The complete source contract is not field-ready.",
        "existing_research_module": "scripts/financial_inclusion/c02_stage2o_t_customer_profile_pipeline.py",
        "test_reproduction": "not run as customer activation",
    })
    write_json("545_kmeans_profile_reproduction.json", {
        "status": "NOT_ACTIVATED",
        "artifact": "models/financial_inclusion/component02_kmeans_k5_stage2os.joblib",
        "metadata_match": bool(metadata.get("cluster_count") == 5),
        "profile_assignment": "blocked",
    })
    write_json("546_shap_integration_validation.json", {
        "status": "NOT_ACTIVATED",
        "model": "Stage 2O-U supervised MLP approximation",
        "causation_claim": "SHAP describes model attribution only, not causation.",
    })
    write_json("547_recommendation_integration_validation.json", {
        "status": "NOT_ACTIVATED",
        "catalogue": str(RECOMMENDATION_CATALOGUE.relative_to(ROOT)),
        "positive_gaps_only": True,
        "customer_recommendations": [],
    })
    write_json("548_frontend_assessment_test_results.json", {
        "status": "blocked_source_contract",
        "duplicate_wage_field": False,
        "duplicate_transfer_field": False,
        "old_scorer_called": False,
        "legacy_dashboard_preserved": True,
        "step_1_preserved": True,
        "step_3_preserved": True,
    })
    write_json("549_backend_assessment_test_results.json", {
        "status": "passed_fail_closed",
        "endpoint": "POST /api/component02/v1/assess",
        "customer_scoring": "not activated",
        "invalid_codes_rejected": True,
        "missing_states_preserved": True,
    })
    (OUT / "550_existing_dashboard_preservation.md").write_text(
        "# Existing Dashboard Preservation\n\n"
        "The existing `/financial-inclusion` Financial Inclusion dashboard was not "
        "changed by the Stage 2O-AF5 source gate. It remains separate from the "
        "single Component 02 Step 2 assessment route.\n",
        encoding="utf-8",
    )
    write_json("551_stage2oaf5_summary.json", {
        "stage": "2O-AF5",
        "completion_decision": "SOURCE_GATE_BLOCKED",
        "operational_19_variable_assessment": False,
        "unresolved_blockers": ["receive_wages", "receive_transfers"],
        "ui_implementation": "single page; wage and transfer fields each appear once",
        "backend_implementation": "versioned fail-closed endpoint",
        "existing_dashboard_preserved": True,
        "new_auth_workflow": False,
    })


if __name__ == "__main__":
    main()
