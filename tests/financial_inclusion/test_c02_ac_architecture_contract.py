"""Architecture/API contract checks for Stage 2O-AC (design only)."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/financial_inclusion/reports/45_component02_application_architecture"
CONTRACT_PATH=OUT/"472_component02_api_contract.json"

def test_contract_is_valid_json_and_declares_versions_and_examples():
    c=json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    assert c["status"]=="DESIGN_ONLY_NOT_IMPLEMENTED"
    assert c["application"]=="existing frontend.api.server:app"
    assert c["form_schema_version"]=="2O-Y-v2.0"
    assert c["profile_model"]["name"]=="KMeans" and c["profile_model"]["primary_assignment_model"]
    assert "illustrative_examples_not_actual_customer_results" in c
    assert c["global_rules"]["response_state_enum"]==["ANSWERED","DONT_KNOW","REFUSED","NOT_ASKED","NOT_APPLICABLE","MISSING"]

def test_endpoint_naming_and_schema_contract_completeness():
    c=json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    endpoints=c["endpoints"]
    assert len({(e["method"],e["path"]) for e in endpoints})==len(endpoints)
    for e in endpoints:
        assert e["operation_id"] and e["path"].startswith("/api/financial-inclusion/")
        assert e["auth"] and "validation" in e and "errors" in e and e["service"]
        assert "request_schema" in e and "response_schema" in e
    assert {e["operation_id"] for e in endpoints} >= {
        "createComponent02Draft","patchComponent02Draft","validateComponent02Draft",
        "submitComponent02Assessment","analyzeComponent02Assessment","listComponent02AssessmentHistory"}

def test_models_blockers_identity_and_missingness_are_preserved():
    c=json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    assert c["profile_model"]["artifact"].endswith("component02_kmeans_k5_stage2os.joblib")
    assert c["global_rules"]["research_only_model"].startswith("fin11c predictor")
    assert c["schemas"]["Readiness"]["properties"]["blocked_variables"]["items"]["type"]=="string"
    assert "identity fields into model features" in c["global_rules"]["customer_identity"]
    assert "never convert" in c["global_rules"]["missing_policy"]
    assert "receive_wages" in c["endpoints"][3]["current_response"]["blocked_variables"]
    assert "receive_transfers" in c["endpoints"][3]["current_response"]["blocked_variables"]
    assert c["endpoints"][5]["current_status"].startswith("blocked")

def test_existing_react_fastapi_compatibility_and_no_implementation():
    s=json.loads((OUT/"479_stage2oac_summary.json").read_text(encoding="utf-8"))
    assert s["implementation_performed"] is False
    assert s["existing_application"]["fastapi_app"]=="frontend/api/server.py:app"
    assert s["existing_application"]["react_app"]=="frontend/web/src/App.tsx"
    assert s["route_design"].startswith("Existing protected React Router")
    assert s["production_api_or_frontend_changes"] is False
    assert s["fin11c_api_exposure"] is False

def test_research_model_and_source_blockers_remain_disabled():
    contract=json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    summary=json.loads((OUT/"479_stage2oac_summary.json").read_text(encoding="utf-8"))
    assert contract["form_schema_status"]=="NOT_FIELD_READY_TWO_SOURCE_MACRO_BLOCKERS"
    assert set(summary["blocked_inputs"])=={"receive_wages","receive_transfers"}
    paths=" ".join(e["path"] for e in contract["endpoints"]).lower()
    assert "fin11c" not in paths
    assert all("barrier_probability" not in e["response_schema"] for e in contract["endpoints"] if isinstance(e["response_schema"],str))
    assert contract["global_rules"]["research_only_model"].find("must not appear")>=0

def test_model_integration_register_and_versioned_database_design():
    with (OUT/"476_component02_model_integration_register.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    km=next(r for r in rows if r["component"]=="Primary profile assignment")
    assert km["customer_api_use"]=="YES AFTER CONTRACT GATE"
    barrier=next(r for r in rows if r["component"]=="Independent barrier classifier")
    assert barrier["customer_api_use"]=="NO; RESEARCH_ONLY"
    db=(OUT/"473_component02_database_design.md").read_text(encoding="utf-8")
    assert "component02_assessments" in db and "component02_responses" in db
    assert "identity" in db.lower() and "never add applicant name" in db.lower()

