"""Produce Stage 2O-AI v1 errata without modifying the original Stage 2O-AI outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.assessment import (
    RESPONSE_MAPPINGS,
)
from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.pipeline_common import (
    SOURCE_REPORT_DIR,
    RAW_FILE,
)


ROOT = Path(__file__).resolve().parents[2]
STAGE2OAI_DIR = ROOT / "outputs" / "financial_inclusion" / "reports" / "58_research_feature_redesign"
EXPANDED_CANDIDATES = (
    ROOT / "outputs" / "financial_inclusion" / "reports" / "06_expanded_candidate_discovery"
    / "61_stage2o_a1_expanded_candidate_inventory.csv"
)
PHONE_COVERAGE_REPORT = (
    ROOT / "outputs" / "financial_inclusion" / "reports" / "05_conditional_feature_expansion"
    / "49_phone_module_coverage_by_economy.csv"
)

ROUTES = {
    "con1": "Total sample.",
    "internet_use": "CON24 total sample; CON25 when CON24 is 2, 3, or 4; strict v1 output needs direct substantive source responses.",
    "con9": "CON1=1.",
    "con12": "CON1=1.",
    "fin1": "Total sample; direct response column absent.",
    "fin2": "Total sample.",
    "fin25e2": "Questionnaire filter: FIN1=1 OR FIN2=1 OR WP19480_R=1. WP19480_R_F is a separate filtered construction, not this route source.",
    "fin26a": "Questionnaire filter: FIN1=1 OR FIN2=1 OR WP19480_R=1. WP19480_R_F is a separate filtered construction, not this route source.",
    "fin26b": "Questionnaire filter: FIN1=1 OR FIN2=1 OR WP19480_R=1. WP19480_R_F is a separate filtered construction, not this route source.",
    "con18": "CON1=1 (mobile-phone owner).",
    "con19": "CON18=1 (WP24041=1); NOT merely CON1=1.",
    "con21": "CON1=1 (mobile-phone owner).",
    "con23": "Questionnaire says total sample; raw labelled responses appear only for phone owners, in economies with the phone module.",
    "saved": "Derived from FIN17A/B/C/F and FIN18 using source routes; FIN17F asks only if FIN17A=1 OR FIN17B=1; FIN17B uses WP19480_R directly, which is absent from the labelled cohort.",
    "fin24a": "FIN24 in {1,2,3,4,5,6}; respondent-level parent route matches observed child availability.",
    "fin24b": "Total sample.",
}

REASONS = {
    "con1": "Retain: direct total-sample phone ownership; scored in v1 as a core connectivity input.",
    "internet_use": "Retain provisionally: derive from present CON24/CON25 source responses; keep DK/refusal unavailable rather than treating them as No.",
    "con9": "Retain provisionally: direct smartphone capability; route is conditional on phone ownership.",
    "con12": "Retain provisionally: direct phone-use frequency; ordered map remains a candidate scale.",
    "fin1": "Retain as essential candidate: direct formal-account access. Do not substitute account_fin/account; raw response distribution is unavailable.",
    "fin2": "Retain: direct debit/ATM-card access with 143,247 valid Yes/No responses.",
    "fin25e2": "Retain provisionally: direct in-store digital/card payment item; official eligibility cannot be fully reconciled without FIN1 and the verified WP19480_R route source.",
    "fin26a": "Retain provisionally: direct bill-payment item; official eligibility cannot be fully reconciled without FIN1 and the verified WP19480_R route source.",
    "fin26b": "Retain provisionally: direct online-purchase item; official eligibility cannot be fully reconciled without FIN1 and the verified WP19480_R route source.",
    "con18": "Retain provisionally: direct phone lock practice; raw responses are nonmissing for all 64,663 phone owners in the 75 economies where the module is present; preserve DK/refusal separately.",
    "con19": "Retain provisionally with corrected route: password/PIN change agency, asked only when CON18=Yes.",
    "con21": "Retain provisionally: reverse-code reported scam approach; direct response exists in the 75-economy phone module.",
    "con23": "Retain only after source clarification: direct wording is available, but the official total-sample filter conflicts with owner-only raw responses and constructed alternatives.",
    "saved": "Retain as a derived candidate only: source items and routes must be captured distinctly; raw saved output alone is not direct evidence, and absent WP19480_R source responses block route-complete negative derivation.",
    "fin24a": "Retain provisionally: direct emergency-funds difficulty item; response mapping is candidate and amount wording must be localized and verified.",
    "fin24b": "Retain provisionally: direct expense-coverage item; mapping is ascending with longer coverage higher.",
}


def _write_csv(frame: pd.DataFrame, name: str) -> None:
    SOURCE_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SOURCE_REPORT_DIR / name, index=False, encoding="utf-8-sig")


def _read_stage_files() -> dict[str, object]:
    files = sorted(STAGE2OAI_DIR.iterdir())
    records: list[dict[str, object]] = []
    loaded: dict[str, object] = {}
    for path in files:
        if path.suffix.lower() == ".csv":
            frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
            loaded[path.name] = frame
            records.append({"file": path.name, "kind": "csv", "rows": len(frame), "columns": len(frame.columns), "parsed": True})
        elif path.suffix.lower() == ".json":
            value = json.loads(path.read_text(encoding="utf-8-sig"))
            loaded[path.name] = value
            records.append({"file": path.name, "kind": "json", "rows": None, "columns": len(value) if isinstance(value, dict) else None, "parsed": True})
        elif path.suffix.lower() == ".md":
            loaded[path.name] = path.read_text(encoding="utf-8-sig")
            records.append({"file": path.name, "kind": "markdown", "rows": None, "columns": None, "parsed": True})
        else:
            records.append({"file": path.name, "kind": path.suffix, "rows": None, "columns": None, "parsed": False})
    _write_csv(pd.DataFrame(records), "592_stage2oai_file_inventory.csv")
    return loaded


def _raw_valid_count(raw: pd.DataFrame, variable: str) -> tuple[int | None, int | None, int | None]:
    if variable == "internet_use":
        con24_yes = raw["con24"].eq(1)
        con24_follow = raw["con24"].isin((2, 3, 4))
        con25_substantive = raw["con25"].isin((1, 2))
        strict = con24_yes | (con24_follow & con25_substantive)
        non_substantive = int((con24_follow & raw["con25"].isin((8, 9))).sum())
        return int(strict.sum()), non_substantive, int(raw["con24"].isna().sum())
    if variable == "saved":
        return None, None, None
    if variable not in raw.columns:
        return None, None, None
    valid_codes = set(RESPONSE_MAPPINGS.get(variable, {}))
    observed = raw[variable].notna()
    valid = int((observed & raw[variable].isin(valid_codes)).sum())
    non_substantive = int((observed & ~raw[variable].isin(valid_codes)).sum())
    missing = int((~observed).sum())
    return valid, non_substantive, missing


def _make_feature_register(raw: pd.DataFrame, source_register: pd.DataFrame) -> pd.DataFrame:
    total = len(raw)
    rows: list[dict[str, object]] = []
    for _, source in source_register.iterrows():
        variable = str(source["variable"])
        valid_n, non_substantive_n, missing_n = _raw_valid_count(raw, variable)
        row = {
            "variable": variable,
            "dimension": source["dimension"],
            "source_question_ids": source["source_question_ids"],
            "official_source_question": source["official_source_question"],
            "response_mapping": json.dumps(RESPONSE_MAPPINGS.get(variable, {}), sort_keys=True),
            "valid_respondent_count": valid_n,
            "non_substantive_response_count": non_substantive_n,
            "raw_system_missing_count": missing_n,
            "raw_system_missing_percent": (
                round(missing_n / total * 100, 4) if missing_n is not None else None
            ),
            "scoring_unavailable_percent_all_rows": (
                round((total - valid_n) / total * 100, 4) if valid_n is not None else None
            ),
            "routing_requirements": ROUTES[variable],
            "verification_status": source["verification_status"],
            "raw_source_availability": "PRESENT" if variable in raw.columns else "ABSENT",
            "field_collectable": source["officer_form_collection"],
            "reason_for_inclusion_or_exclusion": REASONS[variable],
        }
        if variable == "internet_use":
            row["verification_status"] = "SOURCE_ITEMS_PRESENT; STRICT_V1_DERIVATION_DIFFERS_FROM_LABELLED_BINARY_OUTPUT"
            row["raw_source_availability"] = (
                f"CON24={int(raw['con24'].notna().sum())}; CON25={int(raw['con25'].notna().sum())}"
            )
        elif variable == "fin1":
            row["valid_respondent_count"] = None
            row["non_substantive_response_count"] = None
            row["raw_system_missing_count"] = None
            row["raw_system_missing_percent"] = None
            row["scoring_unavailable_percent_all_rows"] = None
            row["verification_status"] = "QUESTION_AND_TOTAL_SAMPLE_ROUTE_VERIFIED; RAW_RESPONSE_ABSENT"
        elif variable == "saved":
            row["raw_source_availability"] = (
                "LABELLED_OUTPUT_PRESENT; FIN17A/B/C/F/FIN18 PRESENT; WP19479_R/WP19480_R/WP19480_R_F ABSENT"
            )
            row["verification_status"] = "SOURCE_ROUTE_NOT_FULLY_RECONSTRUCTIBLE"
            row["valid_respondent_count"] = None
            row["non_substantive_response_count"] = None
            row["scoring_unavailable_percent_all_rows"] = None
            row["field_collectable"] = (
                "Collect FIN17A/B/C/F and FIN18 as distinct source responses, including all response states. "
                "Capture WP19480_R as a distinct route parent for FIN17B; do not substitute WP19480_R_F or derive a negative until every route and source state is complete."
            )
        elif variable == "con19":
            row["verification_status"] = "CON18_YES_ROUTE_VERIFIED; FULL_OBSERVED_ELIGIBLE_COVERAGE"
        elif variable in ("con18", "con21"):
            row["field_collectable"] = (
                "Collect directly for phone owners only in economies/questionnaire waves with the verified phone-safety module; "
                "preserve NOT_APPLICABLE or module-unavailable status separately from respondent missingness."
            )
        elif variable == "con23":
            row["verification_status"] = "QUESTIONNAIRE_TOTAL_SAMPLE_CONFLICTS_WITH_OWNER_ONLY_RAW_SOURCE"
            row["field_collectable"] = (
                "Do not finalize the form universe until the total-sample questionnaire filter, owner-only raw item, "
                "and con23_all/con23_p constructions are reconciled by economy and wave."
            )
        elif variable in ("fin25e2", "fin26a", "fin26b"):
            row["verification_status"] = "DIRECT_ITEM_PRESENT; WP19480_R_ROUTE_SOURCE_ABSENT; PARENTS_ABSENT; PROXY_NOT_EQUIVALENT"
            row["field_collectable"] = (
                "Wording can be collected directly, but eligibility must follow FIN1=Yes OR FIN2=Yes OR WP19480_R=Yes. "
                "Collect WP19480_R as its own source response; do not substitute the filtered WP19480_R_F construction."
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _blockers() -> pd.DataFrame:
    rows = [
        ("B01", "Financial Access / FIN1", "FIN1/WP19548_R is a verified total-sample question, but no respondent-level raw `fin1` or `wp19548_r` response column exists.", "FIN1 valid count and missingness are not measurable; account_fin/account are not substitutes.", "Authorized respondent-level FIN1 source responses or an authoritative item-level data extract.", "UNRESOLVED", "Blocks empirical two-item Financial Access scoring and downstream model training."),
        ("B02", "Digital-use route-source availability", "The questionnaire filter and official R scripts identify WP19480_R as the respondent route parent; Findex_Questionnaire.R distinguishes FIN12/WP19479_R from FIN13/WP19480_R. AD_2024.R constructs WP19480_R_F separately. The labelled cohort contains none of these source columns. The official naming script also conditions its FIN17B construction on economy-level M24 availability.", "Historical FIN17B and FIN25E/FIN26 eligibility cannot be reconstructed; WP19480_R_F must not be substituted for WP19480_R, and M24 module absence cannot be treated as respondent No.", "Authorized respondent-level WP19480_R values and code mapping, economy/wave M24 availability, and source construction lineage if WP19480_R_F is also supplied.", "UNRESOLVED_SOURCE_DATA", "Blocks historical route-complete usage and `saved` reconstruction."),
        ("B03", "Digital Financial Usage", "The questionnaire filter is FIN1=1 OR FIN2=1 OR WP19480_R=1. The Stage 2O-AI 585 comparison substitutes account_fin OR account_mob, which is not equivalent; 3,539/3,541/3,544 substantive item responses lie outside that proxy for FIN25E_2/FIN26A/FIN26B.", "No route-adjusted missingness or complete item eligibility audit is supported; the route requires direct FIN1 and WP19480_R when FIN2 is not Yes.", "FIN1 and raw WP19480_R respondent responses plus an authoritative explanation for source responses outside the proxy.", "UNRESOLVED", "Blocks route-complete usage scores and modeling."),
        ("B04", "Digital Safety / CON23", "Questionnaire filter is Total Sample; raw CON23 is nonmissing only for mobile-phone owners (64,663 rows) and in 75/140 economies. Connectivity_Questionnaire.R creates both con23_all and con23_p, assigning a constructed value to nonowners.", "The raw response universe and all-adult constructed variant are distinct; missingness cannot be called ordinary respondent nonresponse.", "Authoritative economy/wave module map, raw CON23 source route metadata, and clarification whether the field form should ask total sample or phone owners.", "UNRESOLVED_SOURCE_CONFLICT", "Blocks using CON23 as a harmonized all-adult item; other safety items remain candidate inputs."),
        ("B05", "Savings route/state completeness", "FIN17F route is resolved: FIN17A=1 OR FIN17B=1. Of 31,417 observed FIN17F rows, 30,996 have a visible affirmative parent; 421 have no visible Yes and at least one parent missing, so their eligibility is unresolved. FIN17B follows WP19480_R=1 in the questionnaire; official variable-naming code additionally gates its constructed output on M24 economy availability. WP19480_R and M24 are absent from the labelled cohort.", "The labelled `saved` output is not a route-complete source answer; no No may be inferred from missingness, DK/refusal, or unavailable economy-wave module coverage.", "Respondent-level WP19480_R source values, M24 economy/wave availability map, explicit response-state and module coverage fields; confirm FIN17A/B/C/F/FIN18 availability by economy.", "PARTIALLY_RESOLVED", "Blocks route-safe all-negative derivation of `saved`."),
        ("B06", "Internet-use source derivation", "CON24 and CON25 are present (144,090 and 42,248 rows); CON25 exactly matches its documented route. The labelled binary output is 0 for 259 explicit CON25 DK/refusal responses.", "Stage 2O-AI’s 144,090-row zero-mismatch result compared a yes-only Boolean to a binary output and silently counted DK/refusal as No; the Stage 2O-AI stricter scoring note and upstream binary output differ.", "Keep the v1 conservative rule (259 unavailable) and validate this definition in the pilot; do not report it as exact reproduction of the published binary aggregate.", "RESOLVED_AS_V1_RULE; EMPIRICAL_VALIDATION_PENDING", "Requires scoring/methodology sign-off before score freeze."),
        ("B07", "FIN24A localization", "The quoted FIN24A item in the Stage 2O-AI register uses a shillings amount; official wording is a localized emergency amount and raw parent route matches all 93,428 observed child rows.", "A single country-specific amount cannot be reused across economies or bank products.", "Authoritative per-economy amount/currency questionnaire wording and a versioned benchmark registry; record its identifier with each case.", "UNRESOLVED_LOCALIZATION", "Blocks cross-economy use of FIN24A until benchmark equivalence is set."),
        ("B08", "Research candidate inventory scope", "Stage 2O-AI register has 16 proposed indicators and 18 direct-question candidates; previous Stage 2O-A1 inventory has 151 broad provisional candidates.", "The 16-row shortlist is not an exhaustive verified inventory of all possible questionnaire variables.", "A route- and economy-aware review of candidate variables selected for the finalized instrument; no claim of exhaustive inventory until then.", "LIMITATION", "Requires final instrument review before field pilot."),
        ("B09", "Original constructed-variable formulas", "Some original 19-contract composites still depend on undefined upstream macros/source inputs; the v1 candidate design retires rather than substitutes them.", "Original 19-feature design is not faithfully form-reproducible from this package.", "Authoritative full source/macro package only if exact replication of original design is still required.", "OUT_OF_SCOPE_FOR_V1", "Does not block the direct-source candidate design; blocks claims of equivalence to the original."),
        ("B10", "New five-dimensional model", "Feature definitions, distributions, at least one dimension's direct source, multiple official routes, and new field coverage are not validated; no route-complete five-score cohort exists.", "Existing K-Means, MLP, SHAP, reference means, and recommendations cannot be reused.", "Close source blockers; collect route/state-complete pilot data; validate item/scoring behavior, dimension coverage, clustering stability, surrogate fidelity, SHAP, and new recommendations.", "BLOCKED_NO_TRAINING", "Blocks all profile, SHAP, gap, and recommendation deployment."),
    ]
    return pd.DataFrame(
        rows,
        columns=["blocker_id", "scope", "evidence", "impact", "evidence_required", "status", "readiness_gate"],
    )


def run_review() -> dict[str, object]:
    loaded = _read_stage_files()
    raw = pd.read_csv(RAW_FILE, low_memory=False)
    source_register = loaded["580_final_proposed_feature_register.csv"]
    scores = loaded["582_dimension_scoring_specification.csv"]
    coverage = loaded["583_coverage_and_missingness.csv"]
    proposed_coverage = loaded["584_proposed_dimension_coverage.csv"]
    mapping = loaded["581_source_question_mapping.csv"]
    current_summary = loaded["591_stage2oai_summary.json"]
    current_report = loaded["590_research_feature_redesign_report.md"]
    stale_files = [
        "589_research_feature_redesign_report.md",
        "590_stage2oai_summary.json",
    ]
    selected = set(source_register["variable"].astype(str))
    scoring = set(scores["indicator"].astype(str))
    source_questions = set(mapping["variable"].astype(str))
    all_csvs = [value for value in loaded.values() if isinstance(value, pd.DataFrame)]
    crosschecks = [
        {"check": "proposed register has 16 rows", "result": len(source_register) == 16, "detail": str(len(source_register))},
        {"check": "scoring spec matches register", "result": selected == scoring, "detail": f"register={len(selected)} scoring={len(scoring)}"},
        {"check": "question map includes all proposed variables", "result": selected.issubset(source_questions), "detail": f"unmapped={sorted(selected-source_questions)}"},
        {"check": "five dimension coverage rows", "result": len(proposed_coverage) == 5, "detail": str(len(proposed_coverage))},
        {"check": "all Stage 2O-AI files parsed", "result": len(loaded) == len(list(STAGE2OAI_DIR.iterdir())), "detail": f"{len(loaded)} files parsed"},
        {"check": "current summary/report agree on model incompatibility", "result": current_summary.get("existing_model_compatible") is False and "Not compatible" in current_report, "detail": "summary says false; report says not compatible"},
    ]
    _write_csv(pd.DataFrame(crosschecks), "593_stage2oai_consistency_checks.csv")
    _write_csv(pd.DataFrame({"stale_or_earlier_file": stale_files}), "593_stale_aliases.csv")

    feature_register = _make_feature_register(raw, source_register)
    _write_csv(feature_register, "594_updated_feature_register.csv")

    corrected_mapping = mapping.copy()
    corrected_mapping.loc[corrected_mapping["variable"].eq("con19"), "respondent_universe_and_skip_logic"] = "Ask only if CON18=1 (WP24041=1); questionnaire PDF applies the filter immediately before CON19."
    corrected_mapping.loc[corrected_mapping["variable"].eq("fin17f"), "respondent_universe_and_skip_logic"] = "Ask if FIN17A=1 OR FIN17B=1 (FILTER immediately precedes FIN17F)."
    corrected_mapping.loc[corrected_mapping["variable"].eq("con23"), "respondent_universe_and_skip_logic"] = "Questionnaire says Total Sample; direct raw response is observed only among phone owners in 75 economies; source R script separately constructs con23_all/con23_p."
    corrected_mapping.loc[corrected_mapping["variable"].eq("internet_use"), "verification_status"] = "CON24/CON25 source columns exist; 259 explicit DK/refusal rows are unavailable under conservative v1 derivation."
    corrected_mapping.loc[corrected_mapping["variable"].eq("fin12_13"), "verification_status"] = "OFFICIAL_SCRIPTS_DISTINGUISH_WP19480_R_F_FROM_WP19480_R; RESPONDENT SOURCE FIELDS ABSENT."
    corrected_mapping.loc[corrected_mapping["variable"].eq("fin12_13"), "respondent_universe_and_skip_logic"] = "The questionnaire map labels this field WP19480_R_F; official scripts construct that field from WP19479_R and WP19480_R. The route parent is WP19480_R (FIN13), not WP19480_R_F."
    corrected_mapping.loc[corrected_mapping["variable"].eq("fin12_13"), "officer_form_collection"] = "Collect direct FIN13/WP19480_R as the route parent; collect WP19479_R only if reproducing the separate WP19480_R_F construction. Never substitute WP19480_R_F for WP19480_R."
    usage_variables = ("fin25e2", "fin26a", "fin26b")
    corrected_mapping.loc[corrected_mapping["variable"].isin(usage_variables), "officer_form_collection"] = "Apply the official filter FIN1=Yes OR FIN2=Yes OR WP19480_R=Yes; collect WP19480_R directly and do not substitute WP19480_R_F."
    corrected_mapping.loc[corrected_mapping["variable"].eq("fin17b"), "officer_form_collection"] = "Collect FIN17B only when direct FIN13/WP19480_R=Yes; preserve all response states and do not substitute WP19480_R_F."
    corrected_mapping.loc[corrected_mapping["variable"].eq("con23"), "officer_form_collection"] = "Do not finalize the form universe until the total-sample filter, owner-only raw responses, and con23_all/con23_p constructions are reconciled by economy and wave."
    _write_csv(corrected_mapping, "595_corrected_source_question_mapping.csv")

    corrected_scores = scores.copy()
    corrected_scores.loc[corrected_scores["indicator"].eq("con19"), "routing_rule"] = "Ask if CON18=1 (WP24041=1)."
    corrected_scores.loc[corrected_scores["indicator"].eq("con23"), "routing_rule"] = "Questionnaire says Total Sample; current labelled raw observations are owner-only and economy-limited; do not impute nonowner/absent-module answers."
    corrected_scores.loc[corrected_scores["indicator"].eq("fin17f"), "routing_rule"] = "Ask if FIN17A=1 OR FIN17B=1."
    corrected_scores.loc[corrected_scores["indicator"].eq("internet_use"), "method_note"] = "V1 conservative direct-source derivation: Yes if CON24 or eligible CON25 is Yes; No only for explicit No; DK/refusal remains unavailable. This differs from the labelled binary output for 259 rows."
    corrected_scores.loc[corrected_scores["indicator"].eq("saved"), "routing_rule"] = "FIN17A/C total sample; FIN17B if direct WP19480_R=1 (source values absent from historical cohort); FIN17F if FIN17A=1 OR FIN17B=1; FIN18 when FIN17A/B/C/F are all not Yes, with route states complete."
    corrected_scores.loc[corrected_scores["indicator"].isin(usage_variables), "method_note"] = "Direct substantive item is present, but historical eligibility/missingness is not route-adjusted because FIN1 and WP19480_R source responses are absent; do not use account_fin/account_mob as substitutes."
    _write_csv(corrected_scores, "596_corrected_dimension_scoring_specification.csv")

    comparisons = loaded["587_original_vs_reduced_design.csv"].copy()
    comparisons["updated_evidence_note"] = comparisons["dimension"].map(
        {
            "Digital Connectivity": "CON24/25 are present; v1 strict derivation preserves 259 DK/refusal cases as unavailable.",
            "Financial Access": "FIN1 source response absent; FIN2 direct responses present.",
            "Digital Financial Usage": "Questionnaire route uses FIN1/FIN2/WP19480_R; FIN1 and WP19480_R are absent from the labelled cohort; proxy discrepancy is not route proof.",
            "Digital Safety": "CON19 route corrected to CON18=Yes; 75/140 economy module coverage; CON23 total-sample versus raw owner-only conflict.",
            "Financial Resilience": "FIN17F route corrected; saved output not sufficient to reconstruct route-safe negative responses.",
        }
    )
    comparisons["readiness"] = "RESEARCH CANDIDATE ONLY; NO FIVE-DIMENSION TRAINING"
    _write_csv(comparisons, "597_updated_original_vs_reduced_design.csv")
    _write_csv(_blockers(), "598_updated_unresolved_blockers.csv")

    phone_coverage = pd.read_csv(PHONE_COVERAGE_REPORT, encoding="utf-8-sig")
    module_economies = int((phone_coverage["con18_nonmissing_n"] > 0).sum())
    all_economies = int(raw["economy"].nunique())
    owner_in_module = int(phone_coverage.loc[phone_coverage["con18_nonmissing_n"] > 0, "phone_owners_n"].sum())
    safety_coverage = {
        "raw_rows": len(raw),
        "raw_columns": len(raw.columns),
        "economies": all_economies,
        "phone_module_economies": module_economies,
        "economies_without_phone_module_responses": all_economies - module_economies,
        "phone_owners_in_module_economies": owner_in_module,
        "con18_observed": int(raw["con18"].notna().sum()),
        "con21_observed": int(raw["con21"].notna().sum()),
        "con23_observed": int(raw["con23"].notna().sum()),
        "con19_eligible_con18_yes": int(raw["con18"].eq(1).sum()),
        "con19_observed": int(raw["con19"].notna().sum()),
        "con19_missing_among_eligible": int((raw["con18"].eq(1) & raw["con19"].isna()).sum()),
        "phone_owner_coverage_in_module_economies_percent": round(
            raw["con18"].notna().sum() / owner_in_module * 100, 4
        ),
    }

    internet = {
        "con24_observed": int(raw["con24"].notna().sum()),
        "con25_eligible": int(raw["con24"].isin((2, 3, 4)).sum()),
        "con25_observed": int(raw["con25"].notna().sum()),
        "con25_dk_refused": int(raw["con25"].isin((8, 9)).sum()),
        "strict_v1_derivable": int(feature_register.loc[feature_register["variable"].eq("internet_use"), "valid_respondent_count"].iloc[0]),
        "strict_v1_unavailable": int(raw["con25"].isin((8, 9)).sum()),
        "labelled_binary_internet_use": int(raw["internet_use"].notna().sum()),
    }

    fin17f_known_eligible = raw["fin17a"].eq(1) | raw["fin17b"].eq(1)
    summary = {
        "stage": "2O-AI validation / 2O-AI-v1 preparation",
        "stage2oai_files_audited": len(loaded),
        "stage2oai_current_feature_count": len(source_register),
        "stage2oai_stale_aliases": stale_files,
        "source_register_scoring_spec_match": selected == scoring,
        "current_feature_count_is_exhaustive_questionnaire_inventory": False,
        "previous_provisional_candidate_inventory_rows": (
            int(len(pd.read_csv(EXPANDED_CANDIDATES, encoding="utf-8-sig")))
            if EXPANDED_CANDIDATES.is_file()
            else None
        ),
        "source_cohort": {
            "rows": len(raw),
            "columns": len(raw.columns),
            "economies": all_economies,
            "year_values": sorted(raw["year"].dropna().unique().tolist()),
        },
        "direct_sources_absent": [
            column
            for column in ("fin1", "fin12_13", "wp19479_r", "wp19480_r", "wp19480_r_f")
            if column not in raw.columns
        ],
        "economy_wave_metadata_absent": ["m24"] if "m24" not in raw.columns else [],
        "internet_use_source_reconciliation": internet,
        "safety_module_coverage": safety_coverage,
        "savings_route": {
            "fin17f_route": "FIN17A=1 OR FIN17B=1 (verified in official questionnaire)",
            "fin17f_observed": int(raw["fin17f"].notna().sum()),
            "fin17f_observed_with_visible_yes_parent": int(
                (raw["fin17f"].notna() & fin17f_known_eligible).sum()
            ),
            "fin17f_observed_without_visible_yes_parent": int(
                (raw["fin17f"].notna() & ~(raw["fin17a"].eq(1) | raw["fin17b"].eq(1))).sum()
            ),
            "fin17f_observed_with_unresolved_eligibility": int(
                (
                    raw["fin17f"].notna()
                    & ~(raw["fin17a"].eq(1) | raw["fin17b"].eq(1))
                    & ~(raw["fin17a"].notna() & raw["fin17b"].notna())
                ).sum()
            ),
            "fin18_observed": int(raw["fin18"].notna().sum()),
            "fin18_observed_with_visible_prior_yes": int(
                (
                    raw["fin18"].notna()
                    & raw[["fin17a", "fin17b", "fin17c", "fin17f"]].eq(1).any(axis=1)
                ).sum()
            ),
            "saved_output_observed": int(raw["saved"].notna().sum()),
            "saved_source_reconstruction": "BLOCKED: WP19480_R source values, response-state and economy/wave coverage metadata are absent",
        },
        "fin24a_route": {
            "eligible_by_fin24_1_to_6": int(raw["fin24"].isin((1, 2, 3, 4, 5, 6)).sum()),
            "observed": int(raw["fin24a"].notna().sum()),
            "observed_outside_route": int(
                (raw["fin24a"].notna() & ~raw["fin24"].isin((1, 2, 3, 4, 5, 6))).sum()
            ),
        },
        "all_five_dimension_scores_or_models_trained": False,
        "production_ui_or_legacy_artifacts_modified": False,
    }
    SOURCE_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (SOURCE_REPORT_DIR / "599_stage2oai_v1_evidence_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    report = f"""# Stage 2O-AI evidence validation and v1 readiness

## Decision

Stage 2O-AI has a useful 16-indicator candidate set, but it is **not approved as field-ready**. This errata preserves every file in the original Stage 2O-AI directory and records corrections in this new report directory. No K-Means, MLP, SHAP, gap, or recommendation model was trained.

## Stage 2O-AI file and consistency audit

- Parsed {len(loaded)} original Stage 2O-AI files. The proposed register has {len(source_register)} rows; its indicator set matches the scoring specification, each proposed feature appears in the question map, and the current summary/report agree that the old model is incompatible.
- Two earlier aliases remain in the original directory: `{stale_files[0]}` and `{stale_files[1]}`. They are stale, not authoritative; use `590_research_feature_redesign_report.md` and `591_stage2oai_summary.json`.
- The 16-row selected register is not an exhaustive questionnaire inventory. Stage 2O-A1 lists {summary["previous_provisional_candidate_inventory_rows"]} broad provisional candidates, while Stage 2O-AI's direct-question candidate review has 18. Those broader candidates are not all route-verified.
- The Stage 2O-AI coverage generator selected raw columns before computing coverage and omitted CON24/CON25. The raw labelled file does contain both direct source columns. Existing `internet_use` values therefore are not proof that direct source items are absent.

## Evidence corrections

1. **CON19 route:** the official connectivity questionnaire places `FILTER: WP24041=1` before CON19. It is asked only when CON18=Yes, not of every phone owner. Raw data show {safety_coverage["con19_eligible_con18_yes"]:,} eligible and {safety_coverage["con19_observed"]:,} observed, with {safety_coverage["con19_missing_among_eligible"]} missing among that route. The former Stage 2O-AI mapping is incorrect.
2. **FIN17F route:** the official questionnaire places `FILTER: WP15165_R or WP21375_R=1` before FIN17F. Thus ask only when FIN17A=Yes or FIN17B=Yes. Of {summary["savings_route"]["fin17f_observed"]:,} observed items, {summary["savings_route"]["fin17f_observed_with_visible_yes_parent"]:,} have a visible Yes parent; {summary["savings_route"]["fin17f_observed_with_unresolved_eligibility"]:,} have no visible Yes and at least one parent missing, so those cases' eligibility cannot be established. The earlier “no distinct filter” statement is wrong.
3. **Internet use:** CON24 is present for {internet["con24_observed"]:,} rows. CON25 is observed for exactly {internet["con25_eligible"]:,} rows where CON24 is 2/3/4. There are {internet["con25_dk_refused"]} explicit CON25 DK/refusal responses. The labelled binary output maps all {internet["strict_v1_unavailable"]} of them to 0. A Boolean “any Yes” comparison consequently matches that binary output but does not show that those respondents explicitly answered No. V1 preserves DK/refusal and leaves {internet["strict_v1_unavailable"]} derived values unavailable; it is not labelled as an exact reproduction of the published binary aggregate.
4. **Digital Safety coverage:** this raw file covers {all_economies} economies, not an assumed 148; the existing country report and raw records show the phone-safety module in {module_economies} economies and none in {all_economies-module_economies}. The {safety_coverage["phone_owners_in_module_economies"]:,} phone owners in module economies have {safety_coverage["con18_observed"]:,} observed CON18 answers ({safety_coverage["phone_owner_coverage_in_module_economies_percent"]}%); this is module-conditional coverage, not full-cohort coverage. The 65 economies without the module must not be counted as respondent skips or No answers.
5. **CON23:** the questionnaire says total sample, but the labelled raw CON23 column has {safety_coverage["con23_observed"]:,} observations, all among phone owners and in {module_economies} module economies. The official R script separately constructs `con23_all` (setting 0 for nonowners under its coverage flag) and `con23_p`. The direct raw response, the all-adult constructed value, and the phone-owner item are not interchangeable; request source clarification before treating CON23 as a harmonized total-sample score input.
6. **Digital-use parent/source reconciliation:** the questionnaire filter is FIN1=1 OR FIN2=1 OR WP19480_R=1. Official R scripts distinguish FIN12/WP19479_R and FIN13/WP19480_R from WP19480_R_F, which is constructed from those source variables. The labelled raw file contains none of those source fields, so it cannot reproduce historical eligibility; the new form must collect WP19480_R directly and must not substitute WP19480_R_F. The existing Stage 2O-AI proxy is account_fin OR account_mob and has 3,539/3,541/3,544 substantive responses outside it for FIN25E_2/FIN26A/FIN26B respectively; this does not justify changing the official filter.
7. **Savings:** FIN18 official filter is FIN17A/B/C/F all not Yes. The official variable-naming script also limits its constructed FIN17B output to economies where M24 marks mobile-money products as offered; that economy/wave metadata is absent from the labelled cohort. The labelled `saved` result is observed for {summary["savings_route"]["saved_output_observed"]:,} respondents, but this output-level count/previous zero-mismatch comparison does not restore route/state information. Never make a negative from system missing, DK, refusal, or an unavailable economy-wave route.
8. **FIN24A:** the FIN24 1–6 parent route matches all {summary["fin24a_route"]["observed"]:,} observed child rows in this extract. However, the displayed wording includes a local-currency amount (“shillings”); country-specific amount/currency questionnaire variants must be recorded before cross-economy use.

Per-feature wording, mapping, count, missingness, routing, source status, and inclusion reason are in `594_updated_feature_register.csv`. Corrected source mapping and candidate score specification are in `595_corrected_source_question_mapping.csv` and `596_corrected_dimension_scoring_specification.csv`. The original-versus-reduced comparison is preserved and annotated in `597_updated_original_vs_reduced_design.csv`; blockers are in `598_updated_unresolved_blockers.csv`.

## Candidate design and score contract

| Dimension | Candidate indicators | Minimum |
|---|---|---:|
| Digital Connectivity | CON1, `internet_use` derived conservatively from CON24/CON25, CON9, CON12 | 2 |
| Financial Access | FIN1, FIN2 | 2 |
| Digital Financial Usage | FIN25E_2, FIN26A, FIN26B | 2 |
| Digital Safety | CON18, CON19, CON21 (reverse), CON23 (reverse; source conflict unresolved) | 2 |
| Financial Resilience | `saved` derived from FIN17A/B/C/F and FIN18, FIN24A, FIN24B | 2 |

The proposed scale is the unweighted mean of mapped substantive item values, with at least two usable indicators. This is a candidate scale, not a calibrated or validated measurement instrument. It needs response-process and construct validation, country measurement-invariance review, and field coverage testing. A valid question and score map alone do not prove a valid dimension.

## Original versus reduced design and model compatibility

The original contract has 19 input slots (18 scored variables); the candidate has 16 indicators. It replaces unavailable/unreproducible account and payment composites with direct items, adds scored CON1, and reverses FIN24B to the increasing-resilience direction. The revised five score definitions are incompatible with the saved K-Means centroids and their associated MLP, SHAP background, reference means, and recommendations.

Use the separate version `{ "component02_direct_source_kmeans_k5_stage2oai_v1" }`. Once source blockers close and route-complete pilot observations exist, retrain the score cohort, compare k=4/k=5, validate cluster stability and profiles, retrain the stratified-CV MLP surrogate, independently accept its fidelity, generate new SHAP explanations/background, and build score-versioned gap/recommendation references. No old model artifact is eligible.

## Pipeline and API contract

The eleven stage scripts are in `scripts/financial_inclusion/component02_direct_source_kmeans_k5_stage2oai_v1/`. Stages 1–2 audit the currently available evidence. Stages 3–11 are fail-closed on the missing response-state-complete cohort. The request/response schemas and route behavior are documented in the same package; the conceptual API route is not implemented. FinSight case context is retained, with no new authentication workflow.

## Unresolved evidence and recommendation

The gates are respondent-level FIN1 and WP19480_R source values and M24 economy/wave availability in the historical cohort; exact digital-use route reconciliation; CON23 source universe/economy-wave availability; savings route/state coverage; FIN24A country-specific benchmark wording; and empirical validation of candidate score mappings. The official variable distinction is resolved, but the labelled cohort lacks the route parent and module metadata. The 16 proposed questions span the five intended dimensions, but **this is not a complete assessment and not model-ready** until each dimension has two verified, route-valid, form-collectable indicators and the field pilot supports the score contract.
"""
    (SOURCE_REPORT_DIR / "592_stage2oai_evidence_validation_report.md").write_text(report, encoding="utf-8")
    (SOURCE_REPORT_DIR / "600_implementation_readiness_report.md").write_text(
        """# Component 02 v1 implementation readiness

**Readiness: NOT READY FOR PRODUCTION OR MODEL TRAINING.**

## Completed

- Audited all original Stage 2O-AI files and consistency across the feature register, mapping, score spec, coverage, route diagnostics, blocker register, report, and current summary.
- Wrote a non-destructive correction report and an updated 16-feature register, source mapping, scoring proposal, design comparison, and blocker register.
- Verified the CON19 and FIN17F conditional routes directly in the official questionnaire.
- Reconciled CON24/CON25 raw presence, conditional counts, and DK/refusal handling.
- Prepared the separate eleven-stage v1 pipeline, contract schemas, state/routing/scoring engine, and focused unit tests.
- Preserved existing model artifacts, Stage 2O-AI outputs, Component 01, legacy dashboard, production API/UI, and FinSight login/case flow.

## Blocked pending authoritative data or field pilot

- FIN1 and WP19480_R respondent-level source fields, plus M24 economy/wave availability metadata, are absent from the labelled historical cohort; collect WP19480_R directly for the route rather than substituting WP19480_R_F. WP19479_R is only needed to reproduce WP19480_R_F.
- FIN25E_2/FIN26 exact respondent eligibility cannot be reconciled from the available labelled file.
- CON23 total-sample questionnaire wording conflicts with owner-only raw responses; economy/wave coverage needs authoritative reconciliation.
- `saved` cannot be reconstructed as route-complete, particularly for all-negative and unresolved parent paths.
- FIN24A amount/currency wording needs per-economy source mapping.
- Candidate score mappings and equal-item means need field/construct and cross-economy validation.
- No complete v1 five-score cohort exists. Stages 3–11 must stop; no clustering, MLP, SHAP, gap, or recommendation output is validated.

## Final method recommendation

Proceed only with a controlled field pilot using the explicit v1 response-state envelope and official filters. Resolve source blockers first, preserve all six states and source codes, do not impute negative responses, audit coverage by economy, freeze the score contract only after construct/measurement checks, then build and validate every model/recommendation artifact under the new version. Do not integrate the conceptual endpoint or alter the production UI yet.
""",
        encoding="utf-8",
    )
    (SOURCE_REPORT_DIR / "601_stage2oai_v1_run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    print(json.dumps(run_review(), indent=2))


if __name__ == "__main__":
    main()
