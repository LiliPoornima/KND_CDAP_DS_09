"""Generate the Stage 2O-AH reduced-feature research redesign reports."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.financial_inclusion.c02_stage2o_t_customer_profile_pipeline import (
    BASE_MAPS,
    INPUT_VARIABLES,
    MIN_VALID_ITEMS,
    SCORE_DIMENSIONS,
    TRANSACTION_MAPS,
)

SOURCE = ROOT / "data" / "financial_inclusion" / "raw" / "findex_microdata_2025_labelled_update112425.csv"
CODEBOOK = ROOT / "docs" / "research" / "references" / "codebook_microdata_2025.pdf"
OUTPUT_DIR = ROOT / "outputs" / "financial_inclusion" / "reports" / "55_reduced_feature_model_redesign"
ORIGINAL_FEATURES = ROOT / "data" / "financial_inclusion" / "processed" / "fi_component02_final_features.csv"
ORIGINAL_MATRIX = ROOT / "data" / "financial_inclusion" / "processed" / "fi_component02_final_clustering_matrix.csv"
ORIGINAL_BASE = ROOT / "data" / "financial_inclusion" / "processed" / "fi_component02_analysis_base.csv"
ORIGINAL_5D_COHORT = ROOT / "data" / "financial_inclusion" / "processed" / "fi_component02_final_5d_cohort.csv"
KMEANS_MODEL = ROOT / "models" / "financial_inclusion" / "component02_kmeans_k5_stage2os.joblib"
KMEANS_METADATA = ROOT / "models" / "financial_inclusion" / "component02_kmeans_k5_stage2os_metadata.json"
SUPERVISED_MODEL = ROOT / "models" / "financial_inclusion" / "component02_kmeans_profile_supervised_classifier_stage2ot.joblib"
SCORING_SCRIPT = ROOT / "scripts" / "financial_inclusion" / "c02_stage2o_t_customer_profile_pipeline.py"
SHAP_SCRIPT = ROOT / "scripts" / "financial_inclusion" / "c02_stage2o_u_shap_explainer.py"
RECOMMENDATION_SCRIPT = ROOT / "scripts" / "financial_inclusion" / "c02_stage2o_v_recommendation_engine.py"

EXCLUDED_VARIABLES = {"receive_wages", "receive_transfers"}
REMAINING_VARIABLES = [name for name in INPUT_VARIABLES if name not in EXCLUDED_VARIABLES]
SAVED_SOURCE_ITEMS = ["fin17a", "fin17b", "fin17c", "fin17f", "fin18"]
REVISED_DIMENSIONS = {
    "connectivity__score": SCORE_DIMENSIONS["connectivity__score"],
    "digital_safety__score": SCORE_DIMENSIONS["digital_safety__score"],
    "financial_resilience__score": SCORE_DIMENSIONS["financial_resilience__score"],
}
REVISED_MAPPING_OVERRIDES = {
    "fin24b": {1: 0.0, 2: 1 / 3, 3: 2 / 3, 4: 1.0},
}
REVISED_SCORED_VARIABLES = {
    "internet_use",
    "con9",
    "con12",
    "con18",
    "con19",
    "con21",
    "con23",
    "saved",
    "fin24a",
    "fin24b",
}

RESPONSE_LABELS = {
    "con1": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "internet_use": {0: "No", 1: "Yes"},
    "con9": {1: "Smartphone", 2: "Basic text phone", 8: "Don't know", 9: "Refused"},
    "con12": {1: "Daily", 2: "Weekly", 3: "Monthly", 4: "Less than once a month", 7: "Never", 8: "Don't know", 9: "Refused"},
    "account": {0: "No account", 1: "Has account"},
    "account_mob": {0: "No mobile money account", 1: "Has mobile money account"},
    "fin2": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "anydigpayment": {0: "No", 1: "Yes"},
    "pay_utilities": {1: "Account", 2: "Cash only", 3: "Other method", 4: "No utility payment", 5: "Don't know/refused"},
    "receive_wages": {1: "Account", 2: "Cash only", 3: "Other method", 4: "No receipt", 5: "Don't know/refused"},
    "receive_transfers": {1: "Account", 2: "Cash only", 3: "Other method", 4: "No receipt", 5: "Don't know/refused"},
    "domestic_remittances": {1: "Via an account", 2: "Other methods", 3: "Did not send/receive", 4: "Don't know/refused"},
    "con18": {1: "Yes", 2: "No", 8: "Don't know", 9: "Refused"},
    "con19": {1: "Yes, without help", 2: "No", 8: "Don't know", 9: "Refused"},
    "con21": {1: "Yes", 2: "No", 8: "Don't know", 9: "Refused"},
    "con23": {1: "Yes", 2: "No", 8: "Don't know", 9: "Refused"},
    "saved": {0: "No", 1: "Yes"},
    "fin24a": {1: "Very difficult", 2: "Somewhat difficult", 3: "Not difficult", 4: "Don't know", 5: "Refused"},
    "fin24b": {1: "Less than two weeks", 2: "About one month", 3: "About two months", 4: "More than two months", 5: "Don't know", 6: "Refused"},
}

READINESS = {
    "con1": {
        "kind": "Direct questionnaire item",
        "meaning_preserved": "Yes, as context only; it is not an approved scored feature.",
        "source_status": "Codebook/questionnaire item available.",
        "route_status": "Total sample; downstream phone questions are conditional.",
        "safe": False,
        "decision": "CONTEXT_ONLY_NOT_SCORED",
        "reason": "Scenario A explicitly excludes con1 from scoring; retain only as a routing/context field.",
    },
    "internet_use": {
        "kind": "Derived binary indicator",
        "meaning_preserved": "Yes when internet use is evidenced by CON24 or the routed CON25 response.",
        "source_status": "Definition and CON24/CON25 items available; prior raw reconciliation had 144,090 rows and zero mismatches.",
        "route_status": "CON24 total sample; CON25 after CON24=2/3/4.",
        "safe": True,
        "decision": "INCLUDE_DERIVED",
        "reason": "Verified source construction and scorer mapping; store raw response states before deriving.",
    },
    "con9": {
        "kind": "Direct questionnaire item",
        "meaning_preserved": "Yes; source codes distinguish smartphone/basic text phone plus DK/refusal.",
        "source_status": "Codebook/questionnaire item available.",
        "route_status": "Ask only if CON1=1.",
        "safe": True,
        "decision": "INCLUDE_DIRECT",
        "reason": "Original direct response and scoring mapping are documented.",
    },
    "con12": {
        "kind": "Direct questionnaire item",
        "meaning_preserved": "Yes; source frequency categories retain their ordering.",
        "source_status": "Codebook/questionnaire item available.",
        "route_status": "Ask only if CON1=1.",
        "safe": True,
        "decision": "INCLUDE_DIRECT",
        "reason": "Original direct response and scoring mapping are documented.",
    },
    "account": {
        "kind": "Constructed binary indicator",
        "meaning_preserved": "Not established by a simple account-ownership question; official output includes financial and mobile account constructions/marginal signals.",
        "source_status": "Final definition and account output equality are documented; complete construction inputs are not in the labelled CSV.",
        "route_status": "Depends on i24/m24 eligibility and account/payment signals; not fully observable in the labelled CSV.",
        "safe": False,
        "decision": "EXCLUDE_CONSTRUCTION_NOT_COLLECTABLE",
        "reason": "A direct ownership answer is not an evidenced replacement for the constructed output; fin2 alone is insufficient for this dimension.",
    },
    "account_mob": {
        "kind": "Constructed binary indicator",
        "meaning_preserved": "Not established by a simple mobile-money account ownership question; codebook meaning includes use and marginal mobile-payment signals.",
        "source_status": "Final meaning/formula evidence exists, but FIN12 and m24/source eligibility are absent from the labelled CSV.",
        "route_status": "FIN12 filter plus mobile wage/government/agriculture-payment routes.",
        "safe": False,
        "decision": "EXCLUDE_CONSTRUCTION_NOT_COLLECTABLE",
        "reason": "Source response and eligibility inputs needed for a faithful customer value are incomplete.",
    },
    "fin2": {
        "kind": "Direct questionnaire item",
        "meaning_preserved": "Yes; has an ATM/debit card.",
        "source_status": "Codebook/questionnaire item available.",
        "route_status": "Total sample.",
        "safe": False,
        "decision": "DIRECT_BUT_DIMENSION_INFEASIBLE",
        "reason": "It is a valid single financial-access item, but no second defensible input remains after account constructs are excluded.",
    },
    "anydigpayment": {
        "kind": "Constructed binary composite",
        "meaning_preserved": "Not established by a single broad yes/no question; final definition spans multiple payment modes and survey-version logic.",
        "source_status": "Final definition/formula evidence exists; findex_q, FIN12 and internal eligibility/module inputs are absent from the labelled CSV.",
        "route_status": "Multiple conditional payment modules and Q5 abbreviated-survey branch; full input route not available.",
        "safe": False,
        "decision": "EXCLUDE_COMPOSITE_INPUTS_INCOMPLETE",
        "reason": "The broad label does not justify a proxy; complete, version-aware source collection cannot be verified.",
    },
    "pay_utilities": {
        "kind": "Constructed five-category variable",
        "meaning_preserved": "Final categories are defined, but exact source-macro inputs and eligibility are not independently reproducible.",
        "source_status": "Final priority/formula documented; i24/m24 eligibility flags and macro-level recipe are unavailable.",
        "route_status": "FIN30 then FIN31A-D with nested routes; eligibility flags affect final output.",
        "safe": False,
        "decision": "EXCLUDE_ROUTE_AND_ELIGIBILITY_UNRESOLVED",
        "reason": "A direct final-category answer would bypass unknown eligibility and source-method rules.",
    },
    "receive_wages": {
        "kind": "Constructed five-category variable",
        "meaning_preserved": "Final categories known; upstream ts_wg_* formula unresolved.",
        "source_status": "Blocked in Stage 2O-Z; no new source search performed.",
        "route_status": "FIN32/FIN34 route known at a high level; macro universe/precedence unresolved.",
        "safe": False,
        "decision": "EXCLUDED_PER_STAGE2OAH",
        "reason": "Explicitly removed from the proposed contract; never approximate or recreate ts_wg_*.",
    },
    "receive_transfers": {
        "kind": "Constructed five-category variable",
        "meaning_preserved": "Final categories known; upstream ts_gt_* formula unresolved.",
        "source_status": "Blocked in Stage 2O-Z; no new source search performed.",
        "route_status": "FIN37/FIN38/FIN39 route known at a high level; macro universe/precedence unresolved.",
        "safe": False,
        "decision": "EXCLUDED_PER_STAGE2OAH",
        "reason": "Explicitly removed from the proposed contract; never approximate or recreate ts_gt_*.",
    },
    "domestic_remittances": {
        "kind": "Constructed four-category variable",
        "meaning_preserved": "Final categories are defined; single direct category does not establish the send/receive construction.",
        "source_status": "Final construction documented; findex_q/version and complete source universe are absent from the labelled CSV.",
        "route_status": "Separate send/receive filters plus questionnaire-version routing; incomplete for the bank form.",
        "safe": False,
        "decision": "EXCLUDE_VERSION_ROUTING_UNRESOLVED",
        "reason": "Do not infer a final value from category labels or use a partial source-item proxy.",
    },
    "con18": {
        "kind": "Direct questionnaire item",
        "meaning_preserved": "Yes; phone-lock status.",
        "source_status": "Codebook/questionnaire item available.",
        "route_status": "Ask if CON1=1.",
        "safe": True,
        "decision": "INCLUDE_DIRECT",
        "reason": "Original direct response, route and direction are documented; never request the credential.",
    },
    "con19": {
        "kind": "Direct questionnaire item",
        "meaning_preserved": "Yes; ability to change phone PIN/password without help.",
        "source_status": "Codebook/questionnaire item available.",
        "route_status": "Ask only if CON18=1.",
        "safe": True,
        "decision": "INCLUDE_DIRECT",
        "reason": "Original direct response, route and direction are documented; never request the credential.",
    },
    "con21": {
        "kind": "Direct questionnaire item",
        "meaning_preserved": "Yes; reported scam-call/text exposure.",
        "source_status": "Codebook/questionnaire item available.",
        "route_status": "Ask if CON1=1.",
        "safe": True,
        "decision": "INCLUDE_DIRECT_REVERSE_SCORED",
        "reason": "Direct item; yes is reverse-scored because exposure is a safety constraint, not stronger inclusion.",
    },
    "con23": {
        "kind": "Direct questionnaire item",
        "meaning_preserved": "Yes; reported unwanted/offensive-message exposure.",
        "source_status": "Codebook/questionnaire item available.",
        "route_status": "Ask if CON1=1.",
        "safe": True,
        "decision": "INCLUDE_DIRECT_REVERSE_SCORED",
        "reason": "Direct item; yes is reverse-scored because exposure is a safety constraint, not stronger inclusion.",
    },
    "saved": {
        "kind": "Constructed binary indicator",
        "meaning_preserved": "Yes when the source saving construction identifies personal saving/set-aside in the past year.",
        "source_status": "Stage 2O-Y/Z formula and five codebook source items available; prior raw output check had 102,954 comparable rows and zero mismatches.",
        "route_status": "FIN17B/FIN17F/FIN18 have documented conditional routes; capture raw route state and survey coverage.",
        "safe": True,
        "decision": "INCLUDE_DERIVED_FROM_SOURCE_ITEMS",
        "reason": "Use the verified source item OR/coverage construction, not a new aggregate proxy; preserve each raw item state.",
    },
    "fin24a": {
        "kind": "Direct questionnaire item",
        "meaning_preserved": "Yes; difficulty raising emergency funds in the next 30 days.",
        "source_status": "Codebook/questionnaire item available.",
        "route_status": "Ask only when FIN24 is 1-6.",
        "safe": True,
        "decision": "INCLUDE_DIRECT",
        "reason": "Direct response and parent route are documented; substantive difficulty scale has verified direction.",
    },
    "fin24b": {
        "kind": "Direct questionnaire item",
        "meaning_preserved": "Yes; household expense duration after loss of main income.",
        "source_status": "Codebook/questionnaire item available.",
        "route_status": "Direct item; preserve observed response and missing state.",
        "safe": True,
        "decision": "INCLUDE_DIRECT",
        "reason": "Direct response is documented; the AH map follows the codebook's increasing duration order, correcting the original map's reversed direction.",
    },
}

DIMENSION_DECISIONS = [
    {
        "dimension": "Digital Connectivity",
        "status": "SUPPORTED",
        "definition": "Internet use and mobile-phone access/use.",
        "original_inputs": "internet_use; con9; con12",
        "revised_inputs": "internet_use; con9; con12",
        "input_count": 3,
        "eligible_rows_key": "connectivity__score",
        "reason": "All three inputs have source-grounded wording/routing and verified original score mappings; internet_use has a reconciled construction.",
        "scope_change": "None; retained dimension definition and item set.",
    },
    {
        "dimension": "Financial Access",
        "status": "NOT_FEASIBLE",
        "definition": "Account/card ownership and access.",
        "original_inputs": "account; account_mob; fin2",
        "revised_inputs": "",
        "input_count": 0,
        "eligible_rows_key": "financial_access__score",
        "reason": "Only fin2 is a direct, verified input. account/account_mob are constructed and require unavailable eligibility/source signals; one item is below the two-item minimum.",
        "scope_change": "Dimension is explicitly removed from the proposed profile score; no fin2 proxy is promoted to a dimension.",
    },
    {
        "dimension": "Digital Financial Usage",
        "status": "NOT_FEASIBLE",
        "definition": "Making/receiving digital financial transactions.",
        "original_inputs": "anydigpayment; pay_utilities; receive_wages; receive_transfers; domestic_remittances",
        "revised_inputs": "",
        "input_count": 0,
        "eligible_rows_key": "digital_financial_usage__score",
        "reason": "Wages/transfers are explicitly excluded. The remaining composite/constructed inputs require unavailable source/version/eligibility details; no two direct, verified variables remain.",
        "scope_change": "Dimension is explicitly removed, not silently dropped; the 3D result is not a complete financial-inclusion measure.",
    },
    {
        "dimension": "Digital Safety",
        "status": "SUPPORTED",
        "definition": "Phone security practices and reported digital safety exposures.",
        "original_inputs": "con18; con19; con21; con23",
        "revised_inputs": "con18; con19; con21; con23",
        "input_count": 4,
        "eligible_rows_key": "digital_safety__score",
        "reason": "All four are direct items with documented routing and original mappings; exposure items retain verified reverse scoring.",
        "scope_change": "None; retained dimension definition and item set.",
    },
    {
        "dimension": "Financial Resilience",
        "status": "SUPPORTED",
        "definition": "Saving behavior, emergency-fund access difficulty, and household income-loss expense coverage.",
        "original_inputs": "saved; fin24a; fin24b",
        "revised_inputs": "saved; fin24a; fin24b",
        "input_count": 3,
        "eligible_rows_key": "financial_resilience__score",
        "reason": "saved uses the verified codebook/source-item construction; fin24a/fin24b are direct with documented eligibility. AH corrects the original fin24b map to align higher scores with longer expense coverage.",
        "scope_change": "Retained dimension definition and item set; AH proposes a corrected fin24b direction and explicit source-item collection for saved.",
    },
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mapped_frame(
    frame: pd.DataFrame,
    mapping_overrides: dict[str, dict[int, float]] | None = None,
) -> pd.DataFrame:
    base_maps = dict(BASE_MAPS)
    transaction_maps = dict(TRANSACTION_MAPS)
    if mapping_overrides:
        for variable, mapping in mapping_overrides.items():
            if variable in base_maps:
                base_maps[variable] = mapping
            elif variable in transaction_maps:
                transaction_maps[variable] = mapping
            else:
                raise ValueError(f"Cannot override an unmapped scoring variable: {variable}")
    mapped: dict[str, pd.Series] = {
        variable: frame[variable].map(mapping)
        for variable, mapping in base_maps.items()
    }
    mapped.update(
        {
            variable: frame[variable].map(mapping)
            for variable, mapping in transaction_maps.items()
        }
    )
    return pd.DataFrame(mapped, index=frame.index)


def score_dimension(
    mapped: pd.DataFrame,
    variables: list[str],
    minimum_valid_items: int = MIN_VALID_ITEMS,
) -> tuple[pd.Series, pd.Series]:
    """Score with existing verified maps; unmapped/missing values remain NaN."""
    values = mapped[variables]
    valid_counts = values.notna().sum(axis=1)
    scores = values.mean(axis=1).where(valid_counts >= minimum_valid_items)
    return scores, valid_counts


def score_dimensions(
    frame: pd.DataFrame,
    dimensions: dict[str, list[str]],
    mapping_overrides: dict[str, dict[int, float]] | None = None,
) -> pd.DataFrame:
    mapped = _mapped_frame(frame, mapping_overrides)
    output = pd.DataFrame(index=frame.index)
    for name, variables in dimensions.items():
        score, valid_count = score_dimension(mapped, variables)
        output[name] = score
        output[name.replace("__score", "__valid_items")] = valid_count
    return output


def _variable_distribution(series: pd.Series) -> dict[str, int]:
    result: dict[str, int] = {}
    for value, count in series.value_counts(dropna=False).items():
        key = "MISSING" if pd.isna(value) else str(int(value)) if float(value).is_integer() else str(value)
        result[key] = int(count)
    return result


def _score_statistics(series: pd.Series) -> dict[str, Any]:
    observed = series.dropna()
    if observed.empty:
        return {
            "n": 0,
            "missing": int(series.isna().sum()),
            "coverage_percent": 0.0,
            "mean": None,
            "std": None,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "max": None,
        }
    return {
        "n": int(observed.size),
        "missing": int(series.isna().sum()),
        "coverage_percent": round(float(observed.size / len(series) * 100), 4),
        "mean": round(float(observed.mean()), 6),
        "std": round(float(observed.std()), 6),
        "min": round(float(observed.min()), 6),
        "p25": round(float(observed.quantile(0.25)), 6),
        "median": round(float(observed.median()), 6),
        "p75": round(float(observed.quantile(0.75)), 6),
        "max": round(float(observed.max()), 6),
    }


def _route_evidence(frame: pd.DataFrame) -> dict[str, Any]:
    def count(mask: pd.Series) -> int:
        return int(mask.fillna(False).sum())

    phone = frame["con1"].eq(1)
    internet_followup = frame["con24"].isin([2, 3, 4])
    safety_gate = frame["con18"].eq(1)
    fin24a_gate = frame["fin24"].isin([1, 2, 3, 4, 5, 6])
    fin34_gate = frame["fin32"].eq(1)
    fin39_gate = frame["fin37"].eq(1) | frame["fin38"].eq(1)
    return {
        "con1_phone_yes": count(phone),
        "con9_observed_when_phone_yes": count(phone & frame["con9"].notna()),
        "con12_observed_when_phone_yes": count(phone & frame["con12"].notna()),
        "con25_followup_eligible": count(internet_followup),
        "con25_observed_when_eligible": count(internet_followup & frame["con25"].notna()),
        "con25_observed_outside_route": count(~internet_followup & frame["con25"].notna()),
        "con19_followup_eligible": count(safety_gate),
        "con19_observed_when_eligible": count(safety_gate & frame["con19"].notna()),
        "fin24a_eligible": count(fin24a_gate),
        "fin24a_observed_when_eligible": count(fin24a_gate & frame["fin24a"].notna()),
        "fin24a_observed_outside_route": count(~fin24a_gate & frame["fin24a"].notna()),
        "fin34_outer_route": count(fin34_gate),
        "fin39_outer_route": count(fin39_gate),
        "saved_source_question_columns_present": all(name in frame.columns for name in SAVED_SOURCE_ITEMS),
        "saved_source_question_missing_counts": {
            name: int(frame[name].isna().sum()) for name in SAVED_SOURCE_ITEMS
        },
        "saved_output_observed": int(frame["saved"].notna().sum()),
        "saved_source_or_mismatches_on_observed_output": int(
            (
                frame.loc[frame["saved"].notna(), SAVED_SOURCE_ITEMS]
                .eq(1)
                .any(axis=1)
                .astype("int8")
                != frame.loc[frame["saved"].notna(), "saved"].astype("int8")
            ).sum()
        ),
    }


def analyze_dataset(frame: pd.DataFrame, original_matrix: pd.DataFrame | None = None) -> dict[str, Any]:
    missing_features = sorted(set(INPUT_VARIABLES) - set(frame.columns))
    required_routes = {
        "con1", "con24", "con25", "fin24", "fin32", "fin37", "fin38",
        *SAVED_SOURCE_ITEMS,
    }
    missing_routes = sorted(required_routes - set(frame.columns))
    if missing_features or missing_routes:
        raise ValueError(
            f"Input CSV missing model variables {missing_features} or route fields {missing_routes}"
        )

    original_scores = score_dimensions(frame, SCORE_DIMENSIONS)
    revised_scores = score_dimensions(
        frame,
        REVISED_DIMENSIONS,
        mapping_overrides=REVISED_MAPPING_OVERRIDES,
    )
    revised_score_columns = list(REVISED_DIMENSIONS)
    revised_complete_mask = revised_scores[revised_score_columns].notna().all(axis=1)
    original_score_columns = [name for name in SCORE_DIMENSIONS]
    original_raw_complete = original_scores[original_score_columns].notna().all(axis=1)

    variable_rows = []
    for variable in INPUT_VARIABLES:
        original_map = BASE_MAPS.get(variable, TRANSACTION_MAPS.get(variable, {}))
        series = frame[variable]
        eligibility = READINESS[variable]
        variable_rows.append(
            {
                "variable": variable,
                "original_dimension": next(
                    (
                        dim.replace("__score", "")
                        for dim, items in SCORE_DIMENSIONS.items()
                        if variable in items
                    ),
                    "context_only",
                ),
                "original_meaning": {
                    "internet_use": "Used the internet in the past three months.",
                    "account": "Has an account at a financial institution, mobile money account, or both.",
                    "account_mob": "Has a mobile money account under the codebook's operational meaning.",
                    "anydigpayment": "Made or received a digital payment across the documented payment channels.",
                    "pay_utilities": "Utility-payment method/output category.",
                    "receive_wages": "Wage-payment receipt channel/output category.",
                    "receive_transfers": "Government-transfer receipt channel/output category.",
                    "domestic_remittances": "Made or received domestic remittance payment.",
                    "saved": "Personally saved or set aside money in the past year.",
                    "fin24a": "Difficulty raising emergency funds in the next 30 days.",
                    "fin24b": "Household expense coverage after loss of main income.",
                    "con1": "Has a mobile phone for personal calls.",
                    "con9": "Mobile-phone type used most.",
                    "con12": "Frequency of mobile-phone use.",
                    "fin2": "Personally has an ATM/debit card.",
                    "con18": "Phone-lock status.",
                    "con19": "Can change phone PIN/password without help.",
                    "con21": "Exposure to unknown caller/text asking for money.",
                    "con23": "Exposure to unwanted/offensive phone messages.",
                }[variable],
                "input_kind": eligibility["kind"],
                "labelled_csv_domain_counts": json.dumps(
                    _variable_distribution(series), sort_keys=True
                ),
                "missing_count": int(series.isna().sum()),
                "missing_percent": round(float(series.isna().mean() * 100), 4),
                "directly_askable": (
                    "Yes" if eligibility["kind"] == "Direct questionnaire item"
                    else "No as a single final-variable question; source-item capture may be possible"
                ),
                "direct_collection_preserves_meaning": eligibility["meaning_preserved"],
                "source_question_definitions": eligibility["source_status"],
                "routing_status": eligibility["route_status"],
                "original_mapping": json.dumps(original_map, sort_keys=True),
                "revised_mapping": (
                    json.dumps(
                        REVISED_MAPPING_OVERRIDES.get(variable, original_map),
                        sort_keys=True,
                    )
                    if variable in REVISED_SCORED_VARIABLES
                    else "NOT_INCLUDED"
                ),
                "mapping_status": (
                    "Original scorer map is directionally reversed relative to the codebook; AH proposes the opposite direction."
                    if variable == "fin24b"
                    else "Original scorer mapping is verified; only listed score codes contribute."
                    if original_map
                    else "No original score mapping."
                ),
                "eligible_rows_for_source_question": (
                    int(frame["con1"].eq(1).sum())
                    if variable in {"con9", "con12", "con18", "con21", "con23"}
                    else int(frame["con18"].eq(1).sum())
                    if variable == "con19"
                    else int(frame["fin24"].isin([1, 2, 3, 4, 5, 6]).sum())
                    if variable == "fin24a"
                    else int(series.notna().sum())
                ),
                "safe_for_revised_scoring": eligibility["safe"],
                "revised_decision": eligibility["decision"],
                "decision_evidence": eligibility["reason"],
            }
        )

    dimension_rows = []
    score_statistics: dict[str, Any] = {}
    for item in DIMENSION_DECISIONS:
        row = dict(item)
        score_column = item["eligible_rows_key"]
        if item["status"] == "SUPPORTED":
            score = revised_scores[score_column]
            row["scored_respondents"] = int(score.notna().sum())
            row["coverage_percent"] = round(float(score.notna().mean() * 100), 4)
            score_statistics[score_column] = {
                "all_eligible": _score_statistics(score),
                "three_dimension_complete_case": _score_statistics(
                    score.loc[revised_complete_mask]
                ),
            }
        else:
            row["scored_respondents"] = 0
            row["coverage_percent"] = 0.0
            score_statistics[score_column] = None
        dimension_rows.append(row)

    original_matrix_summary: dict[str, Any] = {}
    if original_matrix is not None:
        for column in list(REVISED_DIMENSIONS):
            if column in original_matrix.columns:
                original_matrix_summary[column] = _score_statistics(original_matrix[column])

    raw_source_saved_yes = frame[SAVED_SOURCE_ITEMS].eq(1).any(axis=1)
    saved_observed = frame["saved"].notna()
    saved_mismatches = int(
        (
            raw_source_saved_yes.loc[saved_observed].astype("int8")
            != frame.loc[saved_observed, "saved"].astype("int8")
        ).sum()
    )
    internet_observed = frame["internet_use"].notna()
    internet_formula = (frame["con24"].eq(1) | frame["con25"].eq(1)).astype("int8")
    internet_mismatches = int(
        (
            internet_formula.loc[internet_observed]
            != frame.loc[internet_observed, "internet_use"].astype("int8")
        ).sum()
    )
    base_rows = len(frame)
    return {
        "frame": frame,
        "variable_rows": variable_rows,
        "dimension_rows": dimension_rows,
        "original_scores": original_scores,
        "revised_scores": revised_scores,
        "revised_complete_mask": revised_complete_mask,
        "summary": {
            "stage": "2O-AH",
            "input_csv_rows": int(len(frame)),
            "input_csv_columns": int(frame.shape[1]),
            "candidate_variable_count_excluding_wage_transfer": len(REMAINING_VARIABLES),
            "original_model_variable_count": len(INPUT_VARIABLES),
            "excluded_variables": sorted(EXCLUDED_VARIABLES),
            "revised_scored_variables": sorted(REVISED_SCORED_VARIABLES),
            "revised_scored_variable_count": len(REVISED_SCORED_VARIABLES),
            "context_only_variables": ["con1"],
            "supported_dimensions": [
                row["dimension"] for row in dimension_rows if row["status"] == "SUPPORTED"
            ],
            "not_feasible_dimensions": [
                row["dimension"] for row in dimension_rows if row["status"] == "NOT_FEASIBLE"
            ],
            "minimum_valid_items_per_dimension": MIN_VALID_ITEMS,
            "no_imputation": True,
            "population_weight_used_in_individual_score": False,
            "revised_three_dimension_complete_case_rows": int(revised_complete_mask.sum()),
            "revised_three_dimension_complete_case_percent": round(
                float(revised_complete_mask.mean() * 100), 4
            ),
            "revised_dimension_score_statistics": score_statistics,
            "original_5d_raw_recomputed_complete_rows_using_scorer_minimum": int(
                original_raw_complete.sum()
            ),
            "original_5d_existing_final_features_rows": (
                int(len(pd.read_csv(ORIGINAL_FEATURES, usecols=["wpid_random"])))
                if ORIGINAL_FEATURES.is_file()
                else None
            ),
            "original_5d_existing_clustering_matrix_rows": (
                int(len(original_matrix)) if original_matrix is not None else None
            ),
            "original_matrix_score_statistics": original_matrix_summary,
            "raw_row_count": base_rows,
            "saved_formula_source_item_or_mismatches_on_observed_label": saved_mismatches,
            "saved_formula_source_item_observed_rows": int(saved_observed.sum()),
            "saved_formula_verification_status": (
                "PASS" if saved_mismatches == 0 else "FAIL"
            ),
            "internet_source_formula_observed_rows": int(internet_observed.sum()),
            "internet_source_formula_mismatches": internet_mismatches,
            "internet_source_formula_verification_status": (
                "PASS" if internet_mismatches == 0 else "FAIL"
            ),
            "original_fin24b_mapping": BASE_MAPS["fin24b"],
            "revised_fin24b_mapping": REVISED_MAPPING_OVERRIDES["fin24b"],
            "route_evidence": _route_evidence(frame),
            "modeling_action": (
                "NO_CLUSTERING_OR_SUPERVISED_MODEL_FIT; five dimensions are not defensible "
                "from the candidate customer input contract."
            ),
            "customer_scoring_activated": False,
        },
    }


def _read_inputs() -> tuple[pd.DataFrame, pd.DataFrame | None]:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Labelled Global Findex CSV not found: {SOURCE}")
    frame = pd.read_csv(SOURCE, low_memory=False)
    matrix = (
        pd.read_csv(ORIGINAL_MATRIX, low_memory=False)
        if ORIGINAL_MATRIX.is_file()
        else None
    )
    return frame, matrix


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def _format_score_stats(stats: dict[str, Any] | None) -> str:
    if stats is None:
        return "Not calculated; dimension is not feasible."
    return (
        f"n={stats['n']:,}, mean={stats['mean']}, SD={stats['std']}, "
        f"median={stats['median']}, IQR=({stats['p25']}, {stats['p75']})"
    )


def _write_reports(analysis: dict[str, Any]) -> None:
    summary = analysis["summary"]
    dimension_rows = analysis["dimension_rows"]
    score_stats = summary["revised_dimension_score_statistics"]
    original_stats = summary["original_matrix_score_statistics"]
    complete_n = summary["revised_three_dimension_complete_case_rows"]
    original_matrix_n = summary["original_5d_existing_clustering_matrix_rows"]
    size_increase = complete_n - (original_matrix_n or 0)
    increase_percent = (
        round(size_increase / original_matrix_n * 100, 4)
        if original_matrix_n
        else None
    )

    readiness = analysis["variable_rows"]
    _write_csv(OUTPUT_DIR / "590_reduced_feature_variable_readiness.csv", readiness)
    _write_csv(OUTPUT_DIR / "591_revised_dimension_input_design.csv", dimension_rows)

    original_vs_revised = f"""# Original vs. reduced-feature scoring comparison

## Decision

The 19-variable Scenario A contract is not field-ready. The requested two variables, `receive_wages` and `receive_transfers`, are excluded without approximation. Review of the other 17 shows that only three existing dimensions have at least two defensible inputs for a customer assessment. The revised proposal is therefore an explicitly three-domain score—not a five-dimensional inclusion result.

## Dimension and item coverage

| Dimension | Original Scenario A items | Revised scoring items | Coverage decision |
|---|---:|---|---|
| Digital Connectivity | 3 | `internet_use`, `con9`, `con12` | Supported; unchanged items/definition. |
| Financial Access | 3 | None | **NOT_FEASIBLE**: only `fin2` is direct/verified; `account` and `account_mob` require incomplete constructed inputs. |
| Digital Financial Usage | 5 | None | **NOT_FEASIBLE**: wage/transfer inputs excluded; remaining constructed indicators need unresolved source/version/eligibility inputs. |
| Digital Safety | 4 | `con18`, `con19`, `con21`, `con23` | Supported; unchanged items/definition and reverse scoring. |
| Financial Resilience | 3 | `saved`, `fin24a`, `fin24b` | Supported; same items/definition; `saved` uses its verified source-item construction and AH corrects the reversed `fin24b` scoring direction. |

The ten scored items are not a replacement for the full 17-variable list: six remaining variables are excluded from scoring (`account`, `account_mob`, `fin2`, `anydigpayment`, `pay_utilities`, `domestic_remittances`), and `con1` remains context-only. The two explicitly removed transaction variables are also absent from the revised contract.

## Eligibility and missingness

- Labelled input rows: **{summary['input_csv_rows']:,}**.
- Original saved five-dimensional clustering matrix: **{original_matrix_n:,}** complete rows.
- Revised three-domain score-complete cohort (at least two valid mapped items in each supported dimension): **{complete_n:,} ({summary['revised_three_dimension_complete_case_percent']}%)**, a difference of **{size_increase:+,} ({increase_percent:+.4f}%)** relative to the saved original matrix.
- Original Scenario A maps applied to all raw data produce {summary['original_5d_raw_recomputed_complete_rows_using_scorer_minimum']:,} five-score rows under the scorer's two-item rule. This differs by two from the preserved matrix: the older all-five eligibility flags reject those two records with only two digital-usage items. The saved 46,060-row matrix is preserved; no baseline artifact is rewritten.
- Connectivity and safety retain their original item mappings. Financial resilience retains its items but corrects the original `fin24b` map: the codebook orders responses from less than two weeks to more than two months, so the AH proposal maps longer coverage to a higher resilience score. Original Scenario A scoring and model files are unchanged. Cohort selection and this direction correction both affect the revised resilience distribution.

## Score distributions

| Dimension | Revised eligible population | Revised three-domain complete cases | Original 5D matrix |
|---|---|---|---|
{chr(10).join(
    f"| {row['dimension']} | {_format_score_stats(score_stats[row['eligible_rows_key']]['all_eligible']) if row['status'] == 'SUPPORTED' else 'NOT_FEASIBLE'} | {_format_score_stats(score_stats[row['eligible_rows_key']]['three_dimension_complete_case']) if row['status'] == 'SUPPORTED' else 'NOT_FEASIBLE'} | {_format_score_stats(original_stats.get(row['eligible_rows_key'])) if row['status'] == 'SUPPORTED' else 'Not applicable'} |"
    for row in dimension_rows
)}

Missingness is counted from the labelled CSV. A blank value does not identify whether the original survey response was not asked, not applicable, unanswered, or otherwise missing. No values were imputed.

## Interpretive boundary

The proposed three scores describe connectivity, digital safety, and financial resilience only. They cannot be presented as overall financial inclusion, financial access, or digital financial usage. Do not assign the existing five-cluster profile names to this reduced score space.
"""
    (OUTPUT_DIR / "592_original_vs_revised_scoring_comparison.md").write_text(
        original_vs_revised, encoding="utf-8"
    )

    scoring = """# Revised scoring methodology (research proposal)

## Scope and dimensions

The proposed input contract contains ten scored variables across three explicitly supported dimensions. It preserves the existing Scenario A items and mappings for these dimensions. Financial Access and Digital Financial Usage are marked `NOT_FEASIBLE`; they are not silently omitted from a five-domain summary, and no total five-domain score is calculated.

| Dimension | Items | Mapping (higher means stronger inclusion/resilience) | Aggregation |
|---|---|---|---|
| Digital Connectivity | `internet_use`, `con9`, `con12` | `internet_use`: 0→0, 1→1. `con9`: smartphone 1→1, basic text phone 2→0. `con12`: daily 1→1, weekly 2→0.75, monthly 3→0.50, less than monthly 4→0.25, never 7→0. | Arithmetic mean of valid mapped items; score only with at least 2. |
| Digital Safety | `con18`, `con19`, `con21`, `con23` | `con18` and `con19`: yes 1→1, no 2→0. `con21` and `con23`: exposure yes 1→0, no 2→1 (verified reverse scoring). | Arithmetic mean of valid mapped items; score only with at least 2. |
| Financial Resilience | `saved`, `fin24a`, `fin24b` | `saved`: 0→0, 1→1 after verified construction. `fin24a`: very difficult 1→0, somewhat difficult 2→0.5, not difficult 3→1. AH `fin24b`: less than 2 weeks 1→0, about 1 month 2→1/3, about 2 months 3→2/3, more than 2 months 4→1. | Arithmetic mean of valid mapped items; score only with at least 2. |

`fin24b` is an AH-only correction: the original Scenario A map assigns higher scores to shorter coverage, contrary to the codebook's duration order and the required higher-is-stronger resilience direction. The original scorer and all original artifacts remain unchanged. All other scored mappings are reused. `con1` is a routing/context item only and never contributes to a score. No old eight-input prototype is used.

## Construction and response states

- `internet_use`: use the reconciled source construction, `1` if CON24=1 or routed CON25=1, and `0` when neither is 1 under the verified output formula. Keep CON24/25 raw codes and state metadata; do not collapse response states at collection. This formula had zero mismatches across observed labelled outputs.
- `saved`: derive only from the verified source-item construction over FIN17A/B/C/F and FIN18 with the documented coverage/routing. Codebook source item responses are 1=Yes, 2=No, 3=Don't know, 4=Refused. A missing or not-asked source value must not be filled with 0 outside the official route/coverage rule. Retain the raw responses and route state.
- All direct variables retain their original codes. DK/refusal/unmapped codes are not scoring values. `fin24a` codes 4/5 and `fin24b` codes 5/6 are excluded from scoring but preserved in response storage. Conditional skips remain NOT_ASKED/NOT_APPLICABLE, not No.
- The final score is missing if fewer than two items in a dimension map to a substantive score. No imputation, respondent-level weight, or silent denominator adjustment is used.
- `wgt` is excluded from individual scores; it may be used separately in appropriately designed population summaries.

## Comparison with Scenario A

Scenario A has five dimension definitions and 18 scored features (`con1` is contextual only). The revised research proposal retains three dimensions and ten scored inputs; it removes Financial Access and Digital Financial Usage as infeasible dimensions and excludes six unsupported remaining model variables. It also corrects the `fin24b` scoring direction in the new proposal only. The two wage/transfer variables are excluded as directed. Revised resilience scores are not directly comparable to original Scenario A scores, five-dimensional cluster scores, or profile labels.

Research cohort size, item missingness, and score distributions are reported in `594_revised_cohort_feasibility.json` and `592_original_vs_revised_scoring_comparison.md`. The saved 5D clustering matrix and every original mapping/artifact remain unchanged.
"""
    (OUTPUT_DIR / "593_revised_scoring_methodology.md").write_text(scoring, encoding="utf-8")

    feasibility = {
        "stage": "2O-AH",
        "decision": "THREE_DIMENSION_RESEARCH_SCORE_SUPPORTED; FIVE_DIMENSION_MODEL_NOT_FEASIBLE",
        "customer_scoring_activated": False,
        "clustering_matrix_created": False,
        "new_clustering_model_fitted": False,
        "classifier_fitted": False,
        "shap_generated": False,
        "labelled_csv_rows": summary["input_csv_rows"],
        "revised_scoring_variable_count": len(REVISED_SCORED_VARIABLES),
        "revised_scoring_variables": sorted(REVISED_SCORED_VARIABLES),
        "supported_dimensions": summary["supported_dimensions"],
        "not_feasible_dimensions": summary["not_feasible_dimensions"],
        "dimension_scores": summary["revised_dimension_score_statistics"],
        "eligible_rows_by_original_scenario_a_dimension": {
            dimension: int(
                analysis["original_scores"][dimension].notna().sum()
            )
            for dimension in SCORE_DIMENSIONS
        },
        "revised_complete_case_rows": summary["revised_three_dimension_complete_case_rows"],
        "revised_complete_case_percent": summary["revised_three_dimension_complete_case_percent"],
        "original_matrix_rows": summary["original_5d_existing_clustering_matrix_rows"],
        "raw_original_scorer_minimum_complete_rows": summary[
            "original_5d_raw_recomputed_complete_rows_using_scorer_minimum"
        ],
        "original_matrix_two_row_eligibility_difference": (
            summary["original_5d_raw_recomputed_complete_rows_using_scorer_minimum"]
            - (summary["original_5d_existing_clustering_matrix_rows"] or 0)
        ),
        "saved_source_formula_validation": {
            "observed_output_rows": summary["saved_formula_source_item_observed_rows"],
            "mismatches": summary["saved_formula_source_item_or_mismatches_on_observed_label"],
            "status": summary["saved_formula_verification_status"],
        },
        "internet_source_formula_validation": {
            "observed_output_rows": summary["internet_source_formula_observed_rows"],
            "mismatches": summary["internet_source_formula_mismatches"],
            "status": summary["internet_source_formula_verification_status"],
        },
        "fin24b_mapping_comparison": {
            "original_scenario_a": summary["original_fin24b_mapping"],
            "ah_revised": summary["revised_fin24b_mapping"],
            "reason": (
                "Codebook duration categories increase from less than two weeks to more than two months; "
                "the AH map makes longer expense coverage score higher. Original scoring remains unchanged."
            ),
        },
        "route_evidence": summary["route_evidence"],
        "missingness_is_not_imputed": True,
        "decision_note": (
            "Five dimensions are not defensible because Financial Access has only one verified direct item "
            "and Digital Financial Usage has no two verified, form-collectable inputs after the directed exclusions. "
            "No five-dimensional clustering result is produced. AH corrects the fin24b scoring direction relative "
            "to the preserved Scenario A scorer."
        ),
    }
    (OUTPUT_DIR / "594_revised_cohort_feasibility.json").write_text(
        json.dumps(feasibility, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    model_decision = f"""# Revised model design decision

## Decision

Do not train or report a five-dimensional model. Financial Access is `NOT_FEASIBLE` with only one verified directly collectable candidate (`fin2`); `account` and `account_mob` require unverified/incomplete source inputs. Digital Financial Usage is `NOT_FEASIBLE`: `receive_wages` and `receive_transfers` are excluded as directed, while `anydigpayment`, `pay_utilities`, and `domestic_remittances` lack a complete, verified customer-form source/version/eligibility contract.

The evidence supports a **three-domain research scoring proposal** comprising Digital Connectivity, Digital Safety, and Financial Resilience. The three-domain complete-case cohort has {complete_n:,} respondents ({summary['revised_three_dimension_complete_case_percent']}% of the labelled sample), with at least two valid mapped items in each supported dimension. This is a descriptive scoring cohort, not a clustering result. The AH proposal also corrects the original Scenario A `fin24b` direction so longer expense coverage scores higher; original scoring assets remain untouched.

## Modeling actions and compatibility

- No revised clustering matrix, K-Means candidate, classifier, or SHAP output was produced. The five-dimension branch's prerequisite is not met; the original k=5 model and 46,060-row matrix remain untouched.
- The original K-Means model expects five ordered dimension scores and its original profile names cannot label a three-dimensional score space.
- The existing supervised MLP approximates K-Means profile labels from those same five score inputs; it is not an independent outcome model. No independent outcome is established in this research dataset, so no classifier is trained.
- The prior SHAP output explains the saved surrogate's class probabilities, not an independent outcome or causality. No revised SHAP values are generated without a fitted, validated revised model.
- The existing recommendation engine's reference means/gaps/profile catalog are five-dimensional. Do not reuse them directly. A future three-domain implementation needs a versioned reference cohort and transparent within-domain gap rules.

## Next approved research/implementation gate

After the three-domain contract is approved and source wording/routes are signed off, the next stage may implement the 3D score and train a separate profile model. It must select K using documented separation and stability criteria rather than inheriting k=5, and report only three-domain profiles. A supervised cluster-label model, if later needed for assignment, must be labeled a **profile-assignment surrogate** and validated as such. Recommendations remain decision-support only; they must not make loan approval, creditworthiness, or default-risk decisions or claim intervention effectiveness.

The proposed score is not a complete financial-inclusion assessment: it does not measure Financial Access or Digital Financial Usage. No customer-facing score should be activated in this stage.
"""
    (OUTPUT_DIR / "595_revised_model_design_decision.md").write_text(
        model_decision, encoding="utf-8"
    )

    form_spec = """# Revised customer assessment form specification — AH-3D research contract

## Status and scope

This is a research specification, not a frontend implementation or authorization to activate customer scoring. It collects the approved three-domain inputs only: Digital Connectivity, Digital Safety, and Financial Resilience. Financial Access and Digital Financial Usage are explicitly NOT_FEASIBLE and must not be displayed as scored dimensions. Do not describe the resulting three scores as overall financial inclusion.

Every answer record must store a raw response code separately from a response state: `ANSWERED`, `DONT_KNOW`, `REFUSED`, `NOT_ASKED`, `NOT_APPLICABLE`, or `MISSING/UNANSWERED`. Do not store skipped questions as No. The final score mapping must not overwrite raw codes/states.

## Direct questionnaire items

The following wording/options are the current approved Component 02 schema entries. Keep the exact source code values.

| Question ID / mapped input | Wording | Options and codes | Routing |
|---|---|---|---|
| CON1 / context only | Do you have a mobile phone that you use to make and receive personal calls? | 1 Yes; 2 No; 3 Don't know; 4 Refused | Total sample; not scored. |
| CON24 / `internet_use` source | Have you used the internet in the past 7 days? | 1 Yes; 2 No; 3 Don't know; 4 Refused | Total sample. |
| CON25 / `internet_use` source | If not in the past 7 days, have you used the internet in the past 3 months? | 1 Yes; 2 No; 8 Don't know; 9 Refused | Ask only after CON24=2/3/4. |
| CON9 / `con9` | What type of mobile phone do you use most? | 1 Smartphone; 2 Basic text phone; 8 Don't know; 9 Refused | Ask only if CON1=1. |
| CON12 / `con12` | How often do you use your mobile phone? | 1 Daily; 2 Weekly; 3 Monthly; 4 Less than once a month; 7 Never; 8 Don't know; 9 Refused | Ask only if CON1=1. |
| CON18 / `con18` | Does your mobile phone have a lock, such as a PIN, password, or fingerprint? | 1 Yes; 2 No; 8 Don't know; 9 Refused | Ask if CON1=1; never ask for the credential. |
| CON19 / `con19` | Can you change your phone PIN or password without help? | 1 Yes, without help; 2 No; 8 Don't know; 9 Refused | Ask only if CON18=1; never ask for the credential. |
| CON21 / `con21` | In the past 12 months, have you received a phone call or text from someone you did not know asking for money? | 1 Yes; 2 No; 8 Don't know; 9 Refused | Ask if CON1=1. |
| CON23 / `con23` | In the past 12 months, have you received unwanted or offensive messages, photos, or videos on your phone? | 1 Yes; 2 No; 8 Don't know; 9 Refused | Ask if CON1=1; do not request message content. |
| FIN24 / resilience route parent | What would be your main source of emergency money in the next 30 days? | 1 Savings; 2 Family/relatives/friends; 3 Money from working; 4 Borrowing; 5 Sale of assets; 6 Other source; 7 Could not come up with money; 8 Don't know; 9 Refused | Routing field only; not scored. |
| FIN24A / `fin24a` | How difficult would it be to come up with emergency money in the next 30 days? | 1 Very difficult; 2 Somewhat difficult; 3 Not difficult at all; 4 Don't know; 5 Refused | Ask only if FIN24=1..6. |
| FIN24B / `fin24b` | If your household lost its main source of income, how long could it cover expenses? | 1 Less than two weeks; 2 About one month; 3 About two months; 4 More than two months; 5 Don't know; 6 Refused | Direct item; retain exact source response. |

## Constructed scoring input: `saved`

Do not ask the customer to choose a constructed `saved` code. Collect the source items separately. The codebook provides these exact item labels/definitions; it does not provide every verbatim interviewer prompt, so the implementation must not invent a different prompt.

| Source item | Codebook item label/meaning | Response codes | Routing |
|---|---|---|---|
| FIN17A | Saved at a bank or similar financial institution | 1 Yes; 2 No; 3 Don't know; 4 Refused | Follow the source questionnaire route. |
| FIN17B | Saved using a mobile money account | 1 Yes; 2 No; 3 Don't know; 4 Refused | Ask only of mobile-money account holders; preserve NOT_ASKED when ineligible. |
| FIN17C | Saved using a savings club or a person outside the family | 1 Yes; 2 No; 3 Don't know; 4 Refused | Follow the source questionnaire route. |
| FIN17F | Saved formally for old age | 1 Yes; 2 No; 3 Don't know; 4 Refused | Ask only under the documented account-saving route. |
| FIN18 | Saved for any reason | 1 Yes; 2 No; 3 Don't know; 4 Refused | Ask only when the respondent did not save using the specified account/mobile/group/old-age channels. |

Construction: use the verified Stage 2O-Y/Z `saved` recipe—1 when an included source item is positive; 0 only under the documented covered universe/no-positive rule; otherwise NA. Retain the raw item responses and route/coverage states. Never fill an absent source answer with No. The source formula matched all 102,954 observed labelled outputs with zero mismatches.

## Input-to-score mapping and validation

Use the maps and minimum two valid items per dimension in `593_revised_scoring_methodology.md`. In AH only, FIN24B responses map as 1→0, 2→1/3, 3→2/3, and 4→1 because the ordered categories represent increasing expense coverage. This corrects the original Scenario A direction without changing its artifacts. `internet_use` is derived from CON24/25 using its verified source rule. `saved` is derived from the five source items above. Direct item codes remain unchanged until scoring. DK/refusal and all nonresponse states are preserved and do not contribute a scored value. A dimension score is the mean of its valid mapped items only if at least two items map; otherwise its score is unavailable. No imputation, demographic identity, survey weight, or `con1` value enters an individual score.

Validate code domains, integer codes, and route consistency. A child answered outside its route is a validation error; an eligible child without an answer remains a distinct nonresponse state. FIN24A must be absent/not asked when FIN24 is 7/8/9, and CON25 must be absent/not asked when CON24=1.

## Excluded fields and dimensions

Do not collect `receive_wages` or `receive_transfers` for scoring. Do not substitute direct final-category questions for `account`, `account_mob`, `anydigpayment`, `pay_utilities`, or `domestic_remittances`; their source input/eligibility/version requirements are incomplete. FIN2 is a direct field but is not a scored input because Financial Access has fewer than two defensible items. No Financial Access or Digital Financial Usage score is returned.

No React, API, authentication, or Step 2 workflow changes are included in this stage.
"""
    (OUTPUT_DIR / "596_revised_customer_form_specification.md").write_text(
        form_spec, encoding="utf-8"
    )

    artifact_paths = [
        SOURCE,
        CODEBOOK,
        SCORING_SCRIPT,
        ORIGINAL_FEATURES,
        ORIGINAL_MATRIX,
        ORIGINAL_5D_COHORT,
        ORIGINAL_BASE,
        KMEANS_MODEL,
        KMEANS_METADATA,
        SUPERVISED_MODEL,
        SHAP_SCRIPT,
        RECOMMENDATION_SCRIPT,
    ]
    preserved = [
        {
            "path": str(path.relative_to(ROOT)),
            "sha256": _sha256(path),
            "modified_by_stage": False,
        }
        for path in artifact_paths
        if path.is_file()
    ]
    summary["preserved_original_artifacts"] = preserved
    summary["reports_dir"] = str(OUTPUT_DIR)
    summary["original_input_contract_retained"] = True
    summary["five_dimension_result_created"] = False
    summary["original_artifacts_overwritten"] = False
    summary["recommended_next_step"] = (
        "Implement and validate the AH-3D research contract only after the FIN17 source-item wording/routes "
        "and response-state storage are approved; then retrain a new three-dimensional profile model."
    )
    (OUTPUT_DIR / "597_stage2oah_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame, original_matrix = _read_inputs()
    analysis = analyze_dataset(frame, original_matrix)
    _write_reports(analysis)
    print(
        json.dumps(
            {
                "output_dir": str(OUTPUT_DIR),
                "three_domain_complete_case_rows": analysis["summary"][
                    "revised_three_dimension_complete_case_rows"
                ],
                "supported_dimensions": analysis["summary"]["supported_dimensions"],
                "not_feasible_dimensions": analysis["summary"]["not_feasible_dimensions"],
                "files": sorted(path.name for path in OUTPUT_DIR.iterdir() if path.is_file()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
