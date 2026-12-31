from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/financial_inclusion/component02_direct_source_kmeans_stage2oai_accountproxy_v1/20b_final_source_resolution_feasibility.py"
REPORT = ROOT / "outputs/financial_inclusion/reports/61_component02_accountproxy_v1"


def _load_module():
    spec = importlib.util.spec_from_file_location("stage20b", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_stage20b_source_resolution_outputs_and_integrity():
    module = _load_module()
    summary = module.run()
    cohort = pd.read_csv(module.COHORT, low_memory=False)

    assert len(cohort) == 44_116
    assert cohort["respondent_id"].notna().all()
    assert cohort["respondent_id"].is_unique
    assert summary["indicators"] == 16

    expected = {
        "20b_official_source_inventory.csv",
        "20b_account_fin_source_availability.csv",
        "20b_saved_source_availability.csv",
        "20b_digital_usage_route_resolution.csv",
        "20b_con23_universe_resolution.csv",
        "20b_fin24a_sri_lanka_resolution.csv",
        "20b_questionnaire_practicality.csv",
        "20b_blocker_resolution_status.csv",
        "20b_research_design_options.csv",
        "20b_final_feasibility_summary.json",
        "20b_final_source_resolution_report.md",
    }
    assert expected.issubset({p.name for p in REPORT.iterdir()})

    account = pd.read_csv(REPORT / "20b_account_fin_source_availability.csv")
    assert set(account["official_variable"]) == {
        "wp19548_r", "wp14888_r", "wp19516_r", "wp19508_r", "wp19523_r",
        "wp21389_r", "wp21385_r", "wp21393_r", "wp19504_r", "i24",
    }
    assert not account["independent_training_to_form_parity"].str.contains("YES", case=False).any()

    blockers = pd.read_csv(REPORT / "20b_blocker_resolution_status.csv")
    assert set(blockers.status).issubset({
        "RESOLVED", "PARTIALLY_RESOLVED", "SOURCE_DATA_UNAVAILABLE",
        "OFFICIAL_CLARIFICATION_REQUIRED", "FIELD_VALIDATION_REQUIRED",
    })
    assert blockers.blocker_id.is_unique
    assert blockers.loc[blockers.blocker_id.eq("B03"), "status"].item() == "PARTIALLY_RESOLVED"

    practical = pd.read_csv(REPORT / "20b_questionnaire_practicality.csv").iloc[0]
    assert practical.questionnaire_items == 39
    assert practical.minimum_applicable_questions == 20
    assert practical.maximum_applicable_questions == 39
    assert practical.direct_indicator_question_items == 13
    assert practical.questions_only_for_constructed_indicators == 13
    assert practical.supporting_routing_questions == 11
    assert practical.direct_indicator_question_items + practical.supporting_inputs_for_derived_internet_use + practical.questions_only_for_constructed_indicators + practical.supporting_routing_questions == 39

    saved = pd.read_csv(REPORT / "20b_saved_source_availability.csv")
    assert {"wp15165_r", "wp21375_r", "wp19486_r", "wp21374_r", "wp14914_r"}.issubset(set(saved.official_variable))
    assert json.loads((REPORT / "20b_final_feasibility_summary.json").read_text(encoding="utf-8"))["not_implementation_ready"] is True
