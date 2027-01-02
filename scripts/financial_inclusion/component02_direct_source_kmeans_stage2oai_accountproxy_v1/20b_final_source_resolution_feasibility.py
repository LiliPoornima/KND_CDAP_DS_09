"""Stage 20B: resolve source evidence and applicant-form feasibility.

This stage is descriptive. It reads the fixed Stage 20 questionnaire mapping,
existing cohort, and locally available official source files; it never changes
training data, questionnaire transformations, or fitted model artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "scripts/financial_inclusion/component02_direct_source_kmeans_stage2oai_accountproxy_v1"
REPORT = ROOT / "outputs/financial_inclusion/reports/61_component02_accountproxy_v1"
COHORT = ROOT / "data/financial_inclusion/research/component02_direct_source_kmeans_stage2oai_accountproxy_v1/feature_selected_cohort.csv"
LABELLED = ROOT / "data/financial_inclusion/processed/fi_microdata_preprocessed.csv"
SOURCES = ROOT / "data/financial_inclusion/reference/world_bank_source_materials"

ACCOUNT_VARS = [
    ("wp19548_r", "FIN1: formal financial institution account", "direct account ownership component", "fin1; also applicant FIN1 routing item"),
    ("wp14888_r", "FIN2: personally owns a debit card", "direct account ownership component", "fin2"),
    ("wp19516_r", "FIN39A: government support/public pension paid to a formal account", "account ownership via incoming payment", "government support/pension plus cash-mode route parents"),
    ("wp19508_r", "FIN34A: wages paid to a formal account", "account ownership via incoming payment", "wage receipt plus cash-mode route parents"),
    ("wp19523_r", "FIN43A: agricultural-sale proceeds paid to a formal account", "account ownership via incoming payment", "agricultural receipt plus cash-mode route parents"),
    ("wp21389_r", "FIN39D: government money received to a card", "account ownership via card payment", "government support/pension and cash-mode route parents"),
    ("wp21385_r", "FIN34D: wages paid to a card", "account ownership via card payment", "wage receipt and cash-mode route parent"),
    ("wp19504_r", "FIN31A: utility payment made from a formal account", "account ownership via outgoing payment", "utility-payment route parent"),
    ("wp21393_r", "FIN43D: agricultural-sale proceeds received to a card", "account ownership via card payment", "agricultural receipt and cash-mode route parents"),
]
SAVED_VARS = [
    ("wp15165_r", "FIN17A: saved using an account at a bank/formal institution"),
    ("wp21375_r", "FIN17B: saved using a mobile-money account"),
    ("wp19486_r", "FIN17C: saved through an informal group/person outside family"),
    ("wp21374_r", "FIN17F: saved for old age"),
    ("wp14914_r", "FIN18: saved for any reason"),
]
ACCOUNT_PARENTS = ["wp21386", "wp19515", "wp19507", "wp19522", "wp21388_r", "wp21384_r", "wp21392_r", "wp14940"]
SAVED_ROUTE_PARENTS = ["wp19480_r", "m24", "dev24", "i24", "i21_22", "i17", "i14", "i11"]
DIRECT_ITEMS = {"con1", "con9", "con12", "fin2", "fin25e2", "fin26a", "fin26b", "con18", "con19", "con21", "con23", "fin24a", "fin24b"}


def _write(df: pd.DataFrame, name: str) -> None:
    df.to_csv(REPORT / name, index=False, encoding="utf-8-sig")


def _source_inventory(cohort: pd.DataFrame) -> pd.DataFrame:
    files = [
        ("Official 2025 Findex questionnaire", SOURCES / "findex_2025_questionnaire.pdf", "Question wording and questionnaire routes; no responses"),
        ("Official 2025 connectivity questionnaire", SOURCES / "findex_2025_connectivity_questionnaire.pdf", "Connectivity wording and routes; no responses"),
        ("Official reproducibility package", SOURCES / "global_findex_2025_reproducibility.zip", "Published scripts/materials; no respondent microdata file located in local package"),
        ("Official variable naming script", SOURCES / "global_findex_microdata_variable_naming_script.R", "Maps source columns to labelled variables; no responses"),
        ("Official economy indicator mapping workbook", SOURCES / "indicator_mapping_by_economy_2025.xlsx", "Question/filter mapping; not respondent-level economy availability or answers"),
        ("Official AD_2024 construction script", SOURCES / "extracted_public_code/AD_2024.R", "Defines acc24fin and its I24 gate/source inputs"),
        ("Official constructed variables script", SOURCES / "extracted_public_code/Constructed_Variables.R", "Defines fin_anysavings24 and dev24 gate"),
        ("Official time-series script", SOURCES / "extracted_public_code/Time_Series_Variables.R", "Defines ts_anysavings across waves"),
        ("Official connectivity construction script", SOURCES / "extracted_public_code/Connectivity_Questionnaire.R", "Defines con23_all and con23_p routes"),
        ("Local Stage 12–20 cohort", COHORT, "44,116 research rows and selected fields; not a complete raw official component-response file"),
        ("Local processed labelled respondent dataset", LABELLED, "199 canonical labelled fields for 144,090 respondents; contains published constructs and many question responses, but not every exact WP source ID or module metadata"),
        ("Original labelled respondent dataset expected path", ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv", "Not present at this path; processed labelled respondent data are available separately"),
    ]
    rows = []
    for label, path, content in files:
        exists = path.exists()
        rows.append({"source": label, "local_path": str(path.relative_to(ROOT)), "available_locally": exists,
                     "bytes": path.stat().st_size if exists and path.is_file() else None,
                     "evidence_scope": content})
    return pd.DataFrame(rows)


def run() -> dict:
    REPORT.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(COHORT, low_memory=False)
    questionnaire = pd.read_csv(REPORT / "20_applicant_questionnaire_mapping.csv", keep_default_na=False)
    assert len(cohort) == 44_116, f"Expected fixed cohort of 44,116 rows; found {len(cohort)}"
    assert cohort["respondent_id"].is_unique, "Cohort respondent_id must be unique"
    assert len(questionnaire) == 39 and questionnaire["question_id"].is_unique

    inventory = _source_inventory(cohort)
    _write(inventory, "20b_official_source_inventory.csv")

    account_rows = []
    canonical_account = {"wp19548_r": "fin1", "wp14888_r": "fin2", "wp19516_r": "fin39a", "wp19508_r": "fin34a", "wp19523_r": "fin43a",
                        "wp21389_r": "fin39d", "wp21385_r": "fin34d", "wp19504_r": "fin31a", "wp21393_r": "fin43d"}
    labelled_columns = set(pd.read_csv(LABELLED, nrows=0).columns) if LABELLED.exists() else set()
    for var, definition, role, applicant in ACCOUNT_VARS:
        source_col = f"source_{var}"
        canonical = canonical_account[var]
        label_has = canonical in labelled_columns
        account_rows.append({"official_variable": var, "source_definition": definition, "construction_role": role,
            "canonical_labelled_variable": canonical,
            "available_in_processed_labelled_dataset": label_has,
            "processed_labelled_nonmissing_n": int(pd.read_csv(LABELLED, usecols=[canonical])[canonical].notna().sum()) if label_has else None,
            "available_in_exact_wp_named_local_dataset": False,
            "available_in_stage12_20_cohort": source_col in cohort.columns,
            "cohort_nonmissing_n": int(cohort[source_col].notna().sum()) if source_col in cohort else None,
            "available_in_applicant_questionnaire": var in set(questionnaire.question_id) or canonical in set(questionnaire.question_id),
            "applicant_question_id_or_inputs": applicant,
            "independent_training_to_form_parity": "NO: FIN1 and I24 are absent; conditional route states and exact source mapping still need audit",
            "required_metadata": "I24 economy/wave module indicator; source item route states for conditional FIN34/39/43/31 branches"})
    account_rows += [{"official_variable": v, "source_definition": "Official module/wave availability flag (I24)", "construction_role": "acc24fin eligibility gate",
        "canonical_labelled_variable": v, "available_in_processed_labelled_dataset": v in labelled_columns, "processed_labelled_nonmissing_n": None,
        "available_in_exact_wp_named_local_dataset": False, "available_in_stage12_20_cohort": False,
        "cohort_nonmissing_n": None, "available_in_applicant_questionnaire": False,
        "applicant_question_id_or_inputs": "economy/wave source metadata", "independent_training_to_form_parity": "NO",
        "required_metadata": "Official economy-level I24 inclusion map"} for v in ["i24"]]
    _write(pd.DataFrame(account_rows), "20b_account_fin_source_availability.csv")

    saved_rows = []
    for var, definition in SAVED_VARS:
        scol = f"source_{var.removeprefix('wp').lower()}"
        # Cohort carries FIN17A/B/C/F and FIN18 under canonical source_fin* names.
        canonical = {"wp15165_r": "source_fin17a", "wp21375_r": "source_fin17b", "wp19486_r": "source_fin17c", "wp21374_r": "source_fin17f", "wp14914_r": "source_fin18"}[var]
        label_var = canonical.removeprefix("source_")
        saved_rows.append({"official_variable": var, "mapped_question": definition, "canonical_labelled_variable": label_var, "official_construction_role": "Any-savings OR input in fin_anysavings24 / ts_anysavings",
            "available_in_stage12_20_cohort": canonical in cohort.columns, "cohort_nonmissing_n": int(cohort[canonical].notna().sum()) if canonical in cohort else None,
            "available_in_processed_labelled_dataset": label_var in labelled_columns,
            "processed_labelled_nonmissing_n": int(pd.read_csv(LABELLED, usecols=[label_var])[label_var].notna().sum()) if label_var in labelled_columns else None,
            "available_in_exact_wp_named_local_dataset": False, "questionnaire_mapping_available": True,
            "route_or_scope_note": "FIN17B is conditional on mobile-money route and wave/economy availability; FIN17F/FIN18 have conditional predecessors.",
            "exact_reconstruction": "NO: dev24 and complete respondent route states are absent; official R treats dev24==1 with no observed Yes as 0, a rule that cannot be independently audited here"})
    for var in SAVED_ROUTE_PARENTS:
        saved_rows.append({"official_variable": var, "mapped_question": "Economy/wave or route availability metadata", "canonical_labelled_variable": "", "official_construction_role": "Scope or route gate",
            "available_in_stage12_20_cohort": var in cohort.columns or f"source_{var}" in cohort.columns,
            "cohort_nonmissing_n": int(cohort[var].notna().sum()) if var in cohort else (int(cohort[f"source_{var}"].notna().sum()) if f"source_{var}" in cohort else None),
            "available_in_processed_labelled_dataset": var in labelled_columns, "processed_labelled_nonmissing_n": None,
            "available_in_exact_wp_named_local_dataset": False, "questionnaire_mapping_available": var in {"wp19480_r"},
            "route_or_scope_note": "dev24 gates the 2024 developing-economy savings construction; M24 specifically scopes mobile-money account availability; wave flags are used by the time-series fallback.",
            "exact_reconstruction": "NO: complete economy/wave metadata is not in the local cohort"})
    _write(pd.DataFrame(saved_rows), "20b_saved_source_availability.csv")

    digital = pd.DataFrame([
        {"indicator": ind, "required_route": "FIN1=Yes OR FIN2=Yes OR WP19480_R=Yes", "required_official_inputs": "FIN1/WP19548_R; FIN2/WP14888_R; WP19480_R", "fin1_canonical_response_present": "fin1 absent", "fin2_canonical_response_present": "fin2 present", "wp19480_r_response_present": "Exact response absent; do not substitute WP19480_R_F", "missing_inputs": "FIN1/WP19548_R and WP19480_R historical responses; I24/M24 country-wave context", "local_respondent_level_source_available": "PARTIAL", "status": "SOURCE_DATA_UNAVAILABLE", "finding": "Value mapping is known and FIN2 is available, but historical eligibility cannot be reconstructed without the exact missing route parents."}
        for ind in ["fin25e2", "fin26a", "fin26b"]
    ] + [{"indicator": "FIN25/FIN26 I24/M24 context", "required_route": "Economy/wave module availability as specified by official definitions", "required_official_inputs": "I24/M24 country-wave flags", "missing_inputs": "No full respondent-level I24/M24 map found in the local cohort or source package", "local_respondent_level_source_available": False, "status": "SOURCE_DATA_UNAVAILABLE", "finding": "Questionnaire mapping describes questions/filters; it is not the respondent-level module-availability table."}])
    _write(digital, "20b_digital_usage_route_resolution.csv")

    con23 = pd.DataFrame([{
        "question": "CON23 / WP24046", "verified_route": "LC24=1 AND WP24046=1 AND CON1=1", "official_evidence": "Connectivity_Questionnaire.R creates con23_all and con23_p using lc24, wp24046, and con1_all; official economy mapping workbook identifies CON23 filter as CON1=Yes; official variable record documents interviewer routing to phone owners.",
        "universe_resolution": "Respondent route is resolved as phone owners (CON1=Yes); broader availability is module/economy limited.",
        "economy_module_scope": "Global Findex 2025 documentation describes the Digital Connectivity Tracker as fielded in 75 economies; full local economy-by-wave respondent module map was not found.",
        "status": "PARTIALLY_RESOLVED", "remaining_question": "Obtain the complete official economy/wave module availability list and confirm which CON23 variant aligns to this frozen cohort."}])
    _write(con23, "20b_con23_universe_resolution.csv")

    fin24a = pd.DataFrame([{"country": "Sri Lanka", "country_code": "LKA", "official_amount": None, "currency": None,
        "reference_period": "Within the next 30 days", "benchmark_definition": "1/20 of local GNI per capita", "source_document": "Official Sri Lanka FIN24A microdata variable description and Global Findex 2025 questionnaire", 
        "verification_status": "OFFICIAL_CLARIFICATION_REQUIRED", "finding": "Available official record states the formula/insertion but does not give a concrete amount, currency, or benchmark vintage. No amount is estimated.",
        "next_evidence": "Country-specific questionnaire insertion or authoritative benchmark amount, currency, GNI reference year, and effective date."}])
    _write(fin24a, "20b_fin24a_sri_lanka_resolution.csv")

    conditional = questionnaire["required_or_conditional"].eq("conditional")
    direct_n = len(DIRECT_ITEMS & set(questionnaire.question_id))
    derived_inputs = {"con24", "con25"}
    constructed_only = {"wp19548_r", "wp19516_r", "wp19508_r", "wp19523_r", "wp21389_r", "wp21385_r", "wp19504_r", "wp21393_r", "fin17a", "fin17b", "fin17c", "fin17f", "fin18"}
    supporting = set(questionnaire.question_id) - DIRECT_ITEMS - derived_inputs - constructed_only
    unresolved_wording = ["account_fin component wording/route equivalence", "FIN17B mobile-money source equivalence and M24 scope", "CON23 economy-specific module scope", "FIN24A Sri Lanka concrete amount/currency/vintage"]
    practicality = pd.DataFrame([{
        "questionnaire_items": len(questionnaire), "minimum_applicable_questions": int((~conditional).sum()) + 1, "maximum_applicable_questions": len(questionnaire),
        "minimum_assumption": "All optional branches are legitimately skipped; at least one of FIN17F or FIN18 is asked under the documented savings routes. Actual applicant route frequency is not established.",
        "direct_indicator_question_items": direct_n, "supporting_inputs_for_derived_internet_use": len(derived_inputs),
        "questions_only_for_constructed_indicators": len(constructed_only), "supporting_routing_questions": len(supporting),
        "conditional_items": int(conditional.sum()), "questions_with_unresolved_wording_or_source_equivalence": len(unresolved_wording),
        "unresolved_items": "; ".join(unresolved_wording), "operational_complexity": "High: 20 conditional items, nested account payment branches, three historical usage routes, savings skip logic, and country/wave metadata.",
        "simplification_proposals_only": "Test a separately validated short-form; retain only necessary route parents; explore validated official construct collection where source data are available. No item/indicator is removed here.",
        "status": "FIELD_VALIDATION_REQUIRED"}])
    _write(practicality, "20b_questionnaire_practicality.csv")

    blockers = pd.DataFrame([
        ("B01", "account_fin / acc24fin exact reconstruction", "PARTIALLY_RESOLVED", "Official definition resolved: nine source variables plus I24. Eight canonical question fields are in the processed labelled data; FIN1 and I24 are absent, and independent source-route parity is impossible."),
        ("B02", "FIN25E2/FIN26A/FIN26B historical routes", "SOURCE_DATA_UNAVAILABLE", "Exact route is FIN1 OR FIN2 OR WP19480_R; FIN1/WP19548_R and WP19480_R historical responses plus I24/M24 economy-wave context are unavailable in the local respondent cohort."),
        ("B03", "CON23 universe", "PARTIALLY_RESOLVED", "Official code and mapping resolve respondent eligibility to CON1=Yes; the full economy-wave module list and cohort variant alignment are missing."),
        ("B04", "saved exact reconstruction", "PARTIALLY_RESOLVED", "Official five source inputs and dev24 gate are identified; all five canonical FIN17/FIN18 response fields exist in processed labelled data. dev24 and full economy/wave route metadata are absent; official fallback-to-zero semantics need independent data audit."),
        ("B05", "Sri Lanka FIN24A localization", "OFFICIAL_CLARIFICATION_REQUIRED", "Formula is 1/20 local GNI per capita and 30-day reference is known; concrete amount, currency, and benchmark vintage are not in available local official material."),
        ("B06", "Questionnaire response-process validity", "FIELD_VALIDATION_REQUIRED", "39 items, 20 conditional items, nested routes, unresolved equivalence; conduct officer/cognitive and respondent field validation."),
        ("B07", "Training-to-form parity", "SOURCE_DATA_UNAVAILABLE", "A processed labelled dataset is present with 144,090 rows and canonical source questions, but exact WP-named inputs, required module flags, and route metadata are incomplete; exact parity for constructed/gated features cannot be certified."),
        ("B08", "Profile/model external acceptance", "FIELD_VALIDATION_REQUIRED", "Research artifacts remain candidates; external, operational, compliance, and field acceptance evidence is absent."),
    ], columns=["blocker_id", "blocker", "status", "evidence_and_remaining_gap"])
    _write(blockers, "20b_blocker_resolution_status.csv")

    options = pd.DataFrame([
        ("A", "Preserve all 16 indicators; obtain missing official source inputs", "Complete respondent-level source responses; I24/M24/dev24 and CON23 economy-wave metadata; Sri Lanka FIN24A benchmark; route specifications; independent parity cohort", "Preserves current feature definitions; added source acquisition and parity work", "Unchanged at 44,116 for current model; any new parity cohort is separate evidence", "No feature-selection repeat if the exact 16 definitions and coding remain unchanged; repeat only if parity exposes a required change", "No if definitions and cohort remain identical; retraining required if inputs/coding or cohort materially change", "39 items; high", "Not feasible with current local sources; plausible only after source acquisition", "Still requires response-process, representativeness, and external validation", "Pursue source acquisition and independent parity as long-term path"),
        ("B", "Separately version applicant-compatible feature design", "Approve a new independently reproducible feature contract and training inputs", "Changes research design and creates a new version", "Cannot claim the existing 44,116 cohort supports new features unless rebuilt from source", "Yes, on the new version", "Yes: K-Means, MLP, and SHAP for the new design", "Potentially lower after validated redesign", "Not authorized and not currently implementable without approval", "New profiles are not comparable to K=4 current profiles", "Do not implement or select replacements in this stage"),
        ("C", "Keep model research-only; gated demonstration without live assessments", "Clear demo boundary, synthetic or approved non-applicant examples, human review, and no applicant profile decisions", "No research design change", "Preserved", "No", "No", "Current 39-item form need not be used in live workflow; demonstrate existing artifacts with caveats", "Most feasible immediate step if separately authorized", "Does not establish applicant validity, performance, representativeness, or operational readiness", "Recommended immediate next action: maintain a gated research demonstration while pursuing Option A evidence"),
    ], columns=["option", "description", "additional_evidence_required", "methodology_implications", "effect_on_44116_cohort", "feature_selection_repeat", "kmeans_mlp_shap_retraining", "questionnaire_complexity", "implementation_feasibility", "limitations", "recommended_next_action"])
    _write(options, "20b_research_design_options.csv")

    summary = {
        "stage": "20B", "cohort_rows": len(cohort), "unique_respondent_ids": int(cohort.respondent_id.nunique()), "indicators": 16,
        "questionnaire_items": len(questionnaire), "status_counts": blockers.status.value_counts().to_dict(),
        "resolved_blockers": blockers.loc[blockers.status.eq("RESOLVED"), "blocker_id"].tolist(),
        "partially_resolved_blockers": blockers.loc[blockers.status.eq("PARTIALLY_RESOLVED"), "blocker_id"].tolist(),
        "cannot_resolve_from_current_sources": blockers.loc[blockers.status.isin(["SOURCE_DATA_UNAVAILABLE", "OFFICIAL_CLARIFICATION_REQUIRED"]), "blocker_id"].tolist(),
        "available_account_inputs_in_processed_labelled_data": ["FIN2", "FIN39A", "FIN34A", "FIN43A", "FIN39D", "FIN34D", "FIN31A", "FIN43D"],
        "exact_missing_account_inputs": ["FIN1/WP19548_R response", "I24 economy/wave module map", "full source route and code-equivalence validation"],
        "available_saved_inputs_in_processed_labelled_data": ["FIN17A", "FIN17B", "FIN17C", "FIN17F", "FIN18"],
        "exact_missing_saved_inputs": ["dev24 availability flag", "economy/wave route metadata including M24 where applicable", "independent audit of official skip/missing handling"],
        "historical_digital_usage_missing": ["FIN1/WP19548_R response", "WP19480_R response", "I24/M24 country-wave route context"],
        "existing_model_can_support_applicant_assessment": False,
        "reason": "Exact respondent-level parity is unavailable for account_fin, saved, historical digital usage routes, CON23 module scope, and Sri Lanka FIN24A localization; no field validation exists.",
        "recommended_option": "C", "recommendation": "Retain the current K=4 research model behind a gated demonstration without live applicant assessments, while pursuing Option A source acquisition and parity evidence.",
        "retraining_required_for_recommended_option": False,
        "not_implementation_ready": True,
        "generated_files": [
            "20b_official_source_inventory.csv", "20b_account_fin_source_availability.csv", "20b_saved_source_availability.csv", "20b_digital_usage_route_resolution.csv", "20b_con23_universe_resolution.csv", "20b_fin24a_sri_lanka_resolution.csv", "20b_questionnaire_practicality.csv", "20b_blocker_resolution_status.csv", "20b_research_design_options.csv", "20b_final_feasibility_summary.json", "20b_final_source_resolution_report.md"
        ]
    }
    (REPORT / "20b_final_feasibility_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = f"""# Stage 20B — Final Source Resolution and Implementation Feasibility

## Scope and result

This is a source-resolution review of the fixed 44,116-row, 16-indicator, five-dimension K=4 research version and the existing 39-item questionnaire. No cohort, indicator, questionnaire transformation, model, SHAP output, or production behavior was changed. The current model cannot support applicant assessments because independent training-to-form parity and field validation remain incomplete.

## What official materials resolve

- `account_fin` is `acc24fin`: the official `AD_2024.R` script uses nine respondent variables (`wp19548_r`, `wp14888_r`, `wp19516_r`, `wp19508_r`, `wp19523_r`, `wp21389_r`, `wp21385_r`, `wp21393_r`, `wp19504_r`) and requires `i24 == 1`. The processed labelled dataset contains canonical FIN2, FIN39A, FIN34A, FIN43A, FIN39D, FIN34D, FIN31A, and FIN43D responses. FIN1/WP19548_R and I24 are absent, so this resolves the formula but not independent reproduction.
- `saved` is `ts_anysavings`: its 2024 branch uses `wp15165_r`, `wp21375_r`, `wp19486_r`, `wp21374_r`, and `wp14914_r`, gated by `dev24 == 1`. All five canonical FIN17A/B/C/F and FIN18 responses are in the processed labelled data; the `dev24` gate and complete economy/wave route metadata are not.
- Historical FIN25E2/FIN26A/FIN26B eligibility is FIN1=Yes OR FIN2=Yes OR WP19480_R=Yes. WP19480_R_F is not interchangeable with WP19480_R. Required historical parents and full I24/M24 context are not present locally.
- CON23 respondent routing is supported as phone-owner-only by the official construction code (`lc24`, `wp24046`, and `con1_all`) and the official mapping filter (`CON1=Yes`). The module is economy limited; the exact local economy-wave availability map and alignment to the frozen cohort variant remain unresolved.
- Sri Lanka FIN24A uses a 1/20 local GNI per capita benchmark and asks about obtaining it within 30 days. Available local official evidence does not specify a concrete amount, currency, or benchmark vintage.

## Questionnaire practicality

The form has 39 possible items: 19 unconditional contract items and 20 conditional items. Under the documented savings routes, at least one of FIN17F or FIN18 must be asked, so the route-feasible minimum is 20; the maximum is 39. Actual route frequency is not established. The item roles are 13 direct indicator questions, 2 supporting inputs for derived `internet_use`, 13 questions used only by constructed `account_fin`/`saved` inputs, and 11 supporting route questions (role counts are mutually exclusive for this report). Complexity is high due to nested payment branches, historical mobile-money eligibility, savings skips, and country/wave metadata. Shortening the form is only a proposal for a separately validated design.

## Blocker disposition and options

See `20b_blocker_resolution_status.csv` and `20b_research_design_options.csv`. CON23 respondent routing is partially resolved. Formula/input definitions for account_fin and saved are partially resolved, but exact source parity is not. The missing historical route responses are unavailable in the local source files; Sri Lanka FIN24A needs official clarification; questionnaire and profile validity need field validation.

Option C is the recommended immediate research step: keep the current model in a gated demonstration with no live applicant assessments, while pursuing Option A source acquisition and parity evidence. Option C does not require feature selection or retraining. Option A remains the long-term route to preserving all 16 indicators and would not require retraining if definitions, coding, and training cohort remain identical. Any material feature/data change would require new feature selection and retraining K-Means, MLP, and SHAP. Option B is not implemented or authorized.

## Limits

Local respondent-level source access is incomplete. A processed labelled dataset with 144,090 rows and 199 canonical fields is available, while the expected raw labelled file path is absent. The processed data include many source questions and published constructs but not every exact WP-named field or module flag. Official questionnaire/mapping files document questions and filters, not a complete economy-by-wave availability matrix. No claims of representativeness, validated customer profiles, or implementation readiness are made.
"""
    (REPORT / "20b_final_source_resolution_report.md").write_text(report, encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
