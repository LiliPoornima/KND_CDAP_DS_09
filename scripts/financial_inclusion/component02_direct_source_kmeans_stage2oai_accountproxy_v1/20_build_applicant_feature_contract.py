"""Build Stage 20 questionnaire, transformation and parity research artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1 import (
    applicant_feature_contract as contract,
)
from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.pipeline_common import (
    DATASET_FILE,
    DIMENSIONS,
    REPORT_DIR,
    RESPONSE_MAPPINGS,
    SCORE_CONTRACT_VERSION,
    require_dataset,
)


PACKAGE_DIR = Path(__file__).resolve().parent
QUESTION_ITEMS: list[dict[str, Any]] = []


def _q(
    question_id: str,
    source_variable: str,
    dimension: str,
    source_question: str,
    bank_wording: str,
    *,
    parent: str | None = None,
    condition: str = "Ask all applicants unless a parent condition is stated.",
    transformation: str = "Supporting routing item; not a model indicator.",
    status: str = "SOURCE_QUESTION_DOCUMENTED",
    limitation: str = "Bank-form adaptation requires language and response-process review.",
) -> None:
    options = contract.RESPONSE_CODES[source_variable]
    response_type = "single_select"
    QUESTION_ITEMS.append(
        {
            "question_id": question_id,
            "source_variable": source_variable,
            "dimension": dimension,
            "official_source_question": source_question,
            "proposed_bank_wording": bank_wording,
            "response_type": response_type,
            "response_options": [{"code": code, "label": label} for code, label in options.items()],
            "official_response_codes": {str(code): label for code, label in options.items()},
            "required_or_conditional": "conditional" if parent else "required_for_contract",
            "parent_question_id": parent,
            "conditional_display_logic": condition,
            "missing_response_handling": "Keep missing; do not score and do not convert a skipped item to No.",
            "dont_know_handling": "Keep non-substantive; do not score.",
            "refused_handling": "Keep non-substantive; do not score.",
            "not_applicable_handling": "Keep structurally not applicable; do not score; record parent and route reason.",
            "indicator_transformation_rule": transformation,
            "evidence_source": "World Bank Global Findex Database 2025 questionnaire/codebook; local source files listed in the Stage 20 report.",
            "verification_status": status,
            "remaining_limitations": limitation,
        }
    )


def build_questionnaire_items() -> list[dict[str, Any]]:
    QUESTION_ITEMS.clear()
    dim_connect = "Digital Connectivity"
    dim_access = "Financial Access"
    dim_usage = "Digital Financial Usage"
    dim_safety = "Digital Safety"
    dim_resilience = "Financial Resilience"
    _q("con1", "con1", dim_connect, "Do you have a mobile phone that you use to make and receive personal calls?", "Do you personally have a mobile phone that you use for calls?", transformation="Yes=1; No=0.")
    _q("con24", "con24", dim_connect, "Have you used the Internet in the past seven days, whether on a mobile phone, a computer, or some other device?", "Have you used the internet in the past seven days, on any device?", transformation="Yes sets internet_use=1; No requires CON25.")
    _q("con25", "con25", dim_connect, "Did you use the Internet in the past three months?", "If you did not use the internet in the past seven days, did you use it during the past three months?", parent="con24", condition="Show when CON24=No (the source instrument also routes codes 3/4; these remain non-substantive).", transformation="Used only when CON24=No: Yes=1; No=0.")
    _q("con9", "con9", dim_connect, "Is the main mobile phone you use a smartphone or a basic text phone?", "Is the main mobile phone you use a smartphone or a basic text phone?", parent="con1", condition="Show when CON1=Yes.", transformation="Smartphone=1; basic text phone=0.")
    _q("con12", "con12", dim_connect, "How frequently do you use a mobile phone? Daily, weekly, monthly, or less than once a month?", "How often do you use a mobile phone: daily, weekly, monthly, less than monthly, or never?", parent="con1", condition="Show when CON1=Yes.", transformation="Daily=1; weekly=.75; monthly=.5; less than monthly=.25; never=0.")

    _q("fin1", "fin1", dim_access, "An account can be used to keep or save money, make or receive payments, or receive wages, government payments, or financial help. Do you currently have an account at a bank, savings and credit cooperative, microfinance institution, or similar formal financial institution? Yes or no?", "Do you currently have an account at a bank, savings and credit cooperative, microfinance institution, or similar formal provider?", transformation="Routing parent for FIN25/FIN26; also corresponds to WP19548_R component in acc24fin. Not a replacement for the full constructed feature.")
    _q("fin2", "fin2", dim_access, "A debit or ATM card is connected to an account and lets you withdraw money or buy things, with money taken from that account right away. Do you personally currently have a debit or ATM card?", "Do you personally currently have a debit or ATM card connected to an account?", transformation="Yes=1; No=0. Also WP14888_R input to official acc24fin construction.")
    _q("wp19480_r", "wp19480_r", dim_access, "Do you currently have a mobile money account?", "Do you currently have a mobile money account?", transformation="Routing parent for FIN25/FIN26 and FIN17B; not a model indicator.", limitation="Historical labeled data do not include this source response or its complete route context.")
    account_sources = [
        ("wp19548_r", "Do you currently have an account at a bank or another type of formal financial institution?", "Do you currently have an account at a bank or another formal financial institution?"),
        ("wp19516_r", "FIN39A: You received payments directly into an account at a bank or similar financial institution.", "If you received government support or a public-sector pension, did that payment go directly into a bank or similar account?"),
        ("wp19508_r", "FIN34A: You received payments directly into an account at a bank or similar financial institution.", "If you received wages from an employer, did the wages go directly into a bank or similar account?"),
        ("wp19523_r", "FIN43A: You received payments directly into an account at a bank or similar financial institution.", "If you received money from selling agricultural goods, did it go directly into a bank or similar account?"),
        ("wp21389_r", "FIN39D: In the past 12 months, have you received any money from the government to a card?", "If the government payment was not received in cash, did you receive any government money to a card?"),
        ("wp21385_r", "FIN34D: In the past 12 months, has an employer paid your salary or wages to a card?", "If wages were not received in cash, did your employer pay salary or wages to a card?"),
        ("wp19504_r", "FIN31A: You used an account at a bank or similar financial institution.", "If you made a utility payment, did you use an account at a bank or similar financial institution?"),
        ("wp21393_r", "FIN43D: In the past 12 months, have you received money for the sale of agricultural products, crops, produce, or livestock to a card?", "If agricultural-sale money was not received in cash, did you receive it to a card?"),
    ]
    parent_items = [
        ("wp21386", "FIN37: In the past 12 months, have you personally received any financial support from the government? This does not include wages or work-related payments.", "During the past 12 months, did you personally receive financial support from the government? Do not include wages or work-related payments."),
        ("wp19515", "FIN38: In the past 12 months, have you personally received a pension from the government, military, or public sector?", "During the past 12 months, did you personally receive a government, military, or public-sector pension?"),
        ("wp19507", "FIN32: In the past 12 months, have you received any salary or wages from an employer?", "During the past 12 months, did you receive salary or wages from an employer?"),
        ("wp19522", "FIN42: In the past 12 months, have you personally received money from any source for the sale of agricultural products, crops, produce, or livestock?", "During the past 12 months, did you personally receive money from selling agricultural products, crops, produce, or livestock?"),
        ("wp21388_r", "FIN39C: In the past 12 months, have you received any money from the government in cash?", "During the past 12 months, did you receive government money in cash?"),
        ("wp21384_r", "FIN34C: In the past 12 months, has an employer paid your salary or wages in cash?", "During the past 12 months, did an employer pay your salary or wages in cash?"),
        ("wp21392_r", "FIN43C: In the past 12 months, have you received money from the sale of agricultural products, crops, produce, or livestock in cash?", "During the past 12 months, did you receive money from agricultural sales in cash?"),
        ("wp14940", "FIN30: In the past 12 months, have you personally made regular payments for electricity, water, or trash collection?", "During the past 12 months, did you personally make regular payments for electricity, water, or trash collection?"),
    ]
    for source_variable, source_question, wording in parent_items:
        _q(source_variable, source_variable, dim_access, source_question, wording, transformation="Conditional routing parent for official account-construct component questions; not a model indicator.", status="CONSTRUCT_ROUTE_INPUT_DOCUMENTED", limitation="Must preserve its own conditional state and source provenance.")
    account_routes = {
        "wp19516_r": ("wp21386|wp19515", "Ask when government support (FIN37) or a public-sector pension (FIN38) is Yes."),
        "wp19508_r": ("wp19507", "Ask when receipt of employer wages (FIN32) is Yes."),
        "wp19523_r": ("wp19522", "Ask when agricultural-sale payment receipt (FIN42) is Yes."),
        "wp21389_r": ("wp21386|wp19515|wp21388_r", "Follow FIN39 routing: government support/pension scope, then ask when the cash item is No/DK/refused."),
        "wp21385_r": ("wp19507|wp21384_r", "Follow FIN34 routing: wage receipt, then ask when the cash item is No/DK/refused."),
        "wp19504_r": ("wp14940", "Ask within FIN31 only when the respondent reports a utility payment."),
        "wp21393_r": ("wp19522|wp21392_r", "Follow FIN43 routing: agricultural-sale receipt, then ask when the cash item is No/DK/refused."),
    }
    for source_variable, source_question, wording in account_sources:
        parent, condition = account_routes.get(source_variable, (None, "Ask all applicants."))
        _q(source_variable, source_variable, dim_access, source_question, wording, parent=parent, condition=condition, transformation="Component response for the official acc24fin construct; not a separate model indicator.", status="CONSTRUCT_INPUT_DOCUMENTED", limitation="Several official parent/branch items needed to establish structural not-asked states are not yet represented; complete construct route specification and cohort parity remain blockers.")

    _q("fin25e2", "fin25e2", dim_usage, "In the past 12 months, did you use a mobile phone or card to pay for any in-store purchase?", "During the past 12 months, did you use a mobile phone or card to pay for an in-store purchase?", parent="fin1|fin2|wp19480_r", condition="Show when FIN1=Yes OR FIN2=Yes OR WP19480_R=Yes.", transformation="Yes=1; No=0.", status="QUESTION_AND_PROSPECTIVE_ROUTE_VERIFIED", limitation="Historical training route cannot be audited because FIN1 and WP19480_R are absent from the labeled training data.")
    _q("fin26a", "fin26a", dim_usage, "In the past 12 months, have you personally used a mobile phone or computer to make a bill payment? Do not include transactions made through phone calls.", "During the past 12 months, have you personally used a mobile phone or computer to pay a bill? Do not include payments made by phone call.", parent="fin1|fin2|wp19480_r", condition="Show when FIN1=Yes OR FIN2=Yes OR WP19480_R=Yes.", transformation="Yes=1; No=0.", status="QUESTION_AND_PROSPECTIVE_ROUTE_VERIFIED", limitation="Historical training route cannot be audited because FIN1 and WP19480_R are absent from the labeled training data.")
    _q("fin26b", "fin26b", dim_usage, "In the past 12 months, have you personally used a mobile phone or computer to buy something online that was delivered to you? Do not include transactions made through phone calls.", "During the past 12 months, have you personally used a mobile phone or computer to buy something online that was delivered to you? Do not include phone-call transactions.", parent="fin1|fin2|wp19480_r", condition="Show when FIN1=Yes OR FIN2=Yes OR WP19480_R=Yes.", transformation="Yes=1; No=0.", status="QUESTION_AND_PROSPECTIVE_ROUTE_VERIFIED", limitation="Historical training route cannot be audited because FIN1 and WP19480_R are absent from the labeled training data.")

    _q("con18", "con18", dim_safety, "Is there a lock on the mobile phone that you use, such as a PIN, password, or fingerprint?", "Does the mobile phone you use have a lock, such as a PIN, password, or fingerprint?", parent="con1", condition="Show when CON1=Yes.", transformation="Yes=1; No=0.")
    _q("con19", "con19", dim_safety, "Are you able to change the PIN or password on the mobile phone that you use without help?", "Can you change the PIN or password on the mobile phone you use without help?", parent="con18", condition="Show when CON18=Yes.", transformation="Yes=1; No=0.")
    _q("con21", "con21", dim_safety, "In the past 12 months, did you receive a phone call or SMS/text message on your mobile phone from someone you did not know asking you to send money?", "During the past 12 months, did an unknown person call or text your mobile phone asking you to send money?", parent="con1", condition="Source route says ask when CON1=Yes.", transformation="Reverse mapped: Yes=0; No=1.")
    _q("con23", "con23", dim_safety, "In the past 12 months, have you received unwanted and offensive messages, photos, or videos on your mobile phone?", "During the past 12 months, did you receive unwanted and offensive messages, photos, or videos on your mobile phone?", condition="Unresolved: questionnaire says total sample, while labeled observations are restricted to phone owners in 75 economies. Do not field until resolved.", transformation="Candidate reverse mapping: Yes=0; No=1; live scoring blocked.", status="SOURCE_UNIVERSE_CONFLICT", limitation="No supported universe harmonization is available; unanswered/not-asked must not be scored as No.")

    _q("fin17a", "fin17a", dim_resilience, "In the past 12 months, have you personally saved or set aside any money using an account at a bank or another formal financial institution? This can include another person's account.", "During the past 12 months, did you personally save money using a bank or other formal financial institution account? This can include another person's account.", transformation="Input to published saved construction; not a standalone model indicator.", status="CONSTRUCT_INPUT_DOCUMENTED", limitation="The source construct also depends on FIN17B routing, FIN17C, FIN17F, FIN18, and M24 metadata.")
    _q("fin17b", "fin17b", dim_resilience, "In the past 12 months, have you personally saved or set aside any money using a mobile money account?", "During the past 12 months, did you personally save money using a mobile money account?", parent="wp19480_r+M24", condition="Ask only if WP19480_R=Yes and M24 indicates the item is available in this country/wave.", transformation="Input to published saved construction; not a standalone model indicator.", status="CONSTRUCT_INPUT_DOCUMENTED", limitation="Requires respondent mobile-money response and official economy/wave M24 availability metadata.")
    _q("fin17c", "fin17c", dim_resilience, "In the past 12 months, have you personally saved or set aside any money using an informal savings group/club or a person outside your family?", "During the past 12 months, did you personally save through a savings group/club or with someone outside your family?", transformation="Input to published saved construction; not a standalone model indicator.", status="CONSTRUCT_INPUT_DOCUMENTED")
    _q("fin17f", "fin17f", dim_resilience, "In the past 12 months, have you saved or set aside any money for your old age?", "During the past 12 months, did you save or set aside money for your old age?", parent="fin17a|fin17b", condition="The official codebook says ask when the respondent reports saving using a bank or mobile-money account; preserve the precise route state.", transformation="Input to published saved construction; not a standalone model indicator.", status="CONSTRUCT_INPUT_DOCUMENTED", limitation="The source route must be reconciled against the applicable economy/wave instrument.")
    _q("fin18", "fin18", dim_resilience, "In the past 12 months, have you saved or set aside any money for any reason?", "During the past 12 months, did you save or set aside money for any reason?", parent="fin17a|fin17b|fin17c|fin17f", condition="Ask only when the preceding savings items are not Yes, following official route/state instructions.", transformation="Input to published saved construction; not a standalone model indicator.", status="CONSTRUCT_INPUT_DOCUMENTED", limitation="The public script/source evidence does not resolve all training respondent route states; fail closed for exact parity.")

    _q("fin24", "fin24", dim_resilience, "What would be the main source of money you would use to come up with the official local benchmark within the next 30 days?", "What would be your main source of money to meet the locally specified emergency amount within the next 30 days?", transformation="Routing parent only; not a model indicator.", limitation="Country/wave and benchmark metadata are required; no amount is to be inferred from this wording.")
    _q("fin24a", "fin24a", dim_resilience, "How difficult would it be for you to come up with [insert 1/20 of local GNI per capita] within the next 30 days? Would it be very difficult, somewhat difficult, or not difficult at all?", "Using the officially verified local benchmark shown by the bank, how difficult would it be for you to obtain that amount within the next 30 days?", parent="fin24", condition="Source filter: FIN24 is codes 1 through 6.", transformation="Candidate map: very difficult=0; somewhat difficult=.5; not difficult=1; live scoring blocked without official country benchmark.", status="LOCALIZATION_UNRESOLVED", limitation="Exact Sri Lanka amount/currency/evidence record was not available; do not insert a guessed LKR amount.")
    _q("fin24b", "fin24b", dim_resilience, "Suppose your household lost its main source of income. About how long could you cover expenses using savings, borrowing, selling something you own, help from family/friends, or another way? Select the shorter time frame when between categories.", "If your household lost its main source of income, for about how long could it cover expenses using savings, borrowing, selling something, help from family/friends, or another way? If between choices, select the shorter period.", transformation="Less than two weeks=0; about one month=1/3; about two months=2/3; more than two months=1.")
    return QUESTION_ITEMS


def _response_map(values: pd.Series, variable: str) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").map(RESPONSE_MAPPINGS[variable]).astype(float)


def _parity_table(cohort: pd.DataFrame) -> pd.DataFrame:
    n = len(cohort)
    transformed: dict[str, pd.Series] = {}
    direct = [
        "con1", "con9", "con12", "fin2", "fin25e2", "fin26a", "fin26b",
        "con18", "con19", "con21", "con23", "fin24a", "fin24b",
    ]
    for name in direct:
        transformed[name] = _response_map(cohort[f"source_{name}"], name)
    con24 = pd.to_numeric(cohort["source_con24"], errors="coerce")
    con25 = pd.to_numeric(cohort["source_con25"], errors="coerce")
    internet = pd.Series(np.nan, index=cohort.index, dtype=float)
    internet.loc[con24.eq(1)] = 1.0
    internet.loc[con24.eq(2) & con25.eq(1)] = 1.0
    internet.loc[con24.eq(2) & con25.eq(2)] = 0.0
    transformed["internet_use"] = internet

    # Only source-visible Yes values are independently reconstructable for saved.
    savings_sources = ["source_fin17a", "source_fin17b", "source_fin17c", "source_fin17f", "source_fin18"]
    any_yes = cohort[savings_sources].apply(pd.to_numeric, errors="coerce").eq(1).any(axis=1)
    saved_candidate = pd.Series(np.nan, index=cohort.index, dtype=float)
    saved_candidate.loc[any_yes] = 1.0
    transformed["saved"] = saved_candidate
    transformed["account_fin"] = pd.Series(np.nan, index=cohort.index, dtype=float)

    statuses = {
        "con1": "VERIFIED_MAPPING", "internet_use": "VERIFIED_CONSERVATIVE_DERIVATION",
        "con9": "VERIFIED_MAPPING", "con12": "VERIFIED_MAPPING", "account_fin": "UNVERIFIABLE_COMPONENT_INPUTS_ABSENT",
        "fin2": "VERIFIED_MAPPING", "fin25e2": "VALUE_MAPPING_PARITY_ROUTE_UNRESOLVED",
        "fin26a": "VALUE_MAPPING_PARITY_ROUTE_UNRESOLVED", "fin26b": "VALUE_MAPPING_PARITY_ROUTE_UNRESOLVED",
        "con18": "VERIFIED_MAPPING", "con19": "VERIFIED_MAPPING", "con21": "VERIFIED_REVERSE_MAPPING",
        "con23": "VALUE_MAPPING_PARITY_UNIVERSE_UNRESOLVED", "saved": "PARTIAL_YES_ONLY_ROUTE_UNVERIFIABLE",
        "fin24a": "VALUE_MAPPING_PARITY_LOCALIZATION_UNRESOLVED", "fin24b": "VERIFIED_MAPPING",
    }
    rows = []
    for indicator in [feature for features in DIMENSIONS.values() for feature in features]:
        actual = pd.to_numeric(cohort[f"indicator_{indicator}"], errors="coerce")
        candidate = transformed[indicator]
        pair = actual.notna() & candidate.notna()
        miss_agree = actual.isna().eq(candidate.isna())
        matches = int(np.isclose(actual[pair], candidate[pair], atol=1e-12, rtol=0).sum()) if pair.any() else 0
        observed_source = int(pd.to_numeric(cohort.get(f"source_{indicator}", pd.Series(np.nan, index=cohort.index)), errors="coerce").notna().sum())
        route_unresolved = observed_source if indicator in {"fin25e2", "fin26a", "fin26b"} else 0
        if indicator == "saved":
            route_unresolved = n - int(candidate.notna().sum())
        if indicator == "account_fin":
            unverifiable = n
        elif indicator == "saved":
            unverifiable = n - int(candidate.notna().sum())
        else:
            unverifiable = int((~miss_agree).sum())
        missingness_agreement_n = 0 if indicator == "account_fin" else int(miss_agree.sum())
        rows.append({
            "indicator": indicator,
            "parity_status": statuses[indicator],
            "cohort_n": n,
            "comparable_respondents": int(pair.sum()),
            "matching_transformed_values": matches,
            "mismatches": int(pair.sum()) - matches,
            "match_pct_of_comparable": matches / int(pair.sum()) * 100 if pair.any() else None,
            "missingness_agreement_n": missingness_agreement_n,
            "missingness_agreement_pct": float(miss_agree.mean() * 100) if indicator != "account_fin" else None,
            "one_sided_missingness_n": int((~miss_agree).sum()),
            "unverifiable_respondent_count": unverifiable,
            "unresolved_historical_routing_cases": route_unresolved,
            "exact_parity_established": bool(pair.sum() > 0 and matches == int(pair.sum()) and miss_agree.all() and statuses[indicator].startswith("VERIFIED_")),
            "note": "Direct source-code transformation; no published indicator passthrough." if indicator not in {"account_fin", "saved"} else "Published constructed output is never copied into the applicant transformation.",
        })
    return pd.DataFrame(rows)


def _dimension_parity(cohort: pd.DataFrame, parity: pd.DataFrame) -> pd.DataFrame:
    mapping = _parity_transform_values(cohort)
    rows = []
    for dimension, indicators in DIMENSIONS.items():
        matrix = pd.DataFrame({name: mapping[name] for name in indicators}, index=cohort.index)
        reconstructable = matrix.notna().all(axis=1)
        candidate_score = matrix.mean(axis=1, skipna=False)
        reference = pd.to_numeric(cohort[dimension], errors="coerce")
        comparable = reconstructable & reference.notna()
        difference = (candidate_score[comparable] - reference[comparable]).abs()
        rows.append({
            "dimension": dimension,
            "cohort_n": len(cohort),
            "comparable_reconstructed_scores": int(comparable.sum()),
            "unverifiable_scores": int(len(cohort) - comparable.sum()),
            "matching_scores": int(np.isclose(difference, 0, atol=1e-12, rtol=0).sum()),
            "mismatching_scores": int((~np.isclose(difference, 0, atol=1e-12, rtol=0)).sum()),
            "maximum_absolute_difference": float(difference.max()) if len(difference) else None,
            "mean_absolute_difference": float(difference.mean()) if len(difference) else None,
            "interpretation_status": "VALUE_PARITY_ONLY_ROUTE_OR_UNIVERSE_LIMITATION" if dimension in {"Digital Financial Usage", "Digital Safety"} else "SOURCE_RECONSTRUCTION_PARITY",
            "note": "Computed from mapped source response codes; never from the published indicator column. Route/universe gates still apply." if dimension in {"Digital Financial Usage", "Digital Safety"} else "Only rows with every dimension input independently reconstructed are compared.",
        })
    return pd.DataFrame(rows)


def _parity_transform_values(cohort: pd.DataFrame) -> dict[str, pd.Series]:
    values = {name: _response_map(cohort[f"source_{name}"], name) for name in [
        "con1", "con9", "con12", "fin2", "fin25e2", "fin26a", "fin26b", "con18", "con19", "con21", "con23", "fin24a", "fin24b"
    ]}
    con24 = pd.to_numeric(cohort["source_con24"], errors="coerce")
    con25 = pd.to_numeric(cohort["source_con25"], errors="coerce")
    internet = pd.Series(np.nan, index=cohort.index, dtype=float)
    internet.loc[con24.eq(1)] = 1.0
    internet.loc[con24.eq(2) & con25.eq(1)] = 1.0
    internet.loc[con24.eq(2) & con25.eq(2)] = 0.0
    values["internet_use"] = internet
    savings_sources = ["source_fin17a", "source_fin17b", "source_fin17c", "source_fin17f", "source_fin18"]
    any_yes = cohort[savings_sources].apply(pd.to_numeric, errors="coerce").eq(1).any(axis=1)
    saved = pd.Series(np.nan, index=cohort.index, dtype=float)
    saved.loc[any_yes] = 1.0
    values["saved"] = saved
    values["account_fin"] = pd.Series(np.nan, index=cohort.index, dtype=float)
    return values


def _request_schema() -> dict[str, Any]:
    response_properties = {
        "state": {"enum": [state.value for state in contract.ResponseState]},
        "source_code": {"type": ["integer", "null"]},
        "provenance": {
            "type": "object",
            "required": ["captured_at", "capture_method", "operator_id"],
            "properties": {
                "captured_at": {"type": "string", "format": "date-time"},
                "capture_method": {"enum": ["BANK_OFFICER", "SECURE_SELF_REPORT", "IMPORT"]},
                "operator_id": {"type": "string", "minLength": 1},
                "source_reference": {"type": "string"},
            },
            "additionalProperties": False,
        },
    }
    properties: dict[str, Any] = {}
    for item in QUESTION_ITEMS:
        variable = item["source_variable"]
        codes = contract.RESPONSE_CODES[variable]
        substantive_codes = [code for code, label in codes.items() if label not in {"Don't know", "Refused"}]
        dk_codes = [code for code, label in codes.items() if label == "Don't know"]
        refused_codes = [code for code, label in codes.items() if label == "Refused"]
        properties[item["question_id"]] = {
            "allOf": [
                {"type": "object", "required": ["state", "source_code", "provenance"], "properties": response_properties, "additionalProperties": False},
                {"properties": {"source_code": {"type": ["integer", "null"], "enum": [*contract.RESPONSE_CODES[variable].keys(), None]}}},
                {"if": {"properties": {"state": {"const": "ANSWERED"}}}, "then": {"properties": {"source_code": {"enum": substantive_codes}}}},
                {"if": {"properties": {"state": {"const": "DONT_KNOW"}}}, "then": {"properties": {"source_code": {"enum": dk_codes}}}},
                {"if": {"properties": {"state": {"const": "REFUSED"}}}, "then": {"properties": {"source_code": {"enum": refused_codes}}}},
                {"if": {"properties": {"state": {"enum": ["MISSING", "NOT_ASKED", "NOT_APPLICABLE"]}}}, "then": {"properties": {"source_code": {"type": "null"}}}},
            ]
        }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "component02_applicant_feature_contract_v1/request.schema.json",
        "title": "Component 02 Stage 20 candidate applicant questionnaire request",
        "type": "object",
        "required": ["assessment_contract_version", "questionnaire_version", "country_code", "module_availability", "localization", "responses"],
        "properties": {
            "assessment_contract_version": {"const": contract.ASSESSMENT_CONTRACT_VERSION},
            "questionnaire_version": {"const": contract.QUESTIONNAIRE_VERSION},
            "country_code": {"type": "string", "pattern": "^[A-Z]{3}$"},
            "module_availability": {"type": "object", "properties": {"I24": {"type": ["boolean", "null"]}, "M24": {"type": ["boolean", "null"]}, "evidence_source": {"type": "string"}}, "required": ["I24", "M24", "evidence_source"], "additionalProperties": False},
            "localization": {"type": "object", "required": ["country_code", "currency", "benchmark_id", "amount", "evidence_source", "verification_status"], "properties": {"country_code": {"type": "string"}, "currency": {"type": ["string", "null"]}, "benchmark_id": {"type": ["string", "null"]}, "amount": {"type": ["number", "null"], "exclusiveMinimum": 0}, "evidence_source": {"type": ["string", "null"]}, "verification_status": {"enum": ["OFFICIALLY_VERIFIED", "UNRESOLVED"]}}, "additionalProperties": False},
            "responses": {"type": "object", "properties": properties, "additionalProperties": False},
        },
        "additionalProperties": False,
    }


def _response_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "component02_applicant_feature_contract_v1/response.schema.json",
        "title": "Component 02 Stage 20 candidate applicant feature response",
        "type": "object",
        "required": ["assessment_contract_version", "questionnaire_version", "country_code", "indicators", "dimensions", "validation_errors", "unresolved_indicators", "assessment_readiness", "profile_assignment_permitted", "assessment_block_reasons"],
        "properties": {
            "assessment_contract_version": {"const": contract.ASSESSMENT_CONTRACT_VERSION},
            "questionnaire_version": {"const": contract.QUESTIONNAIRE_VERSION},
            "country_code": {"type": "string"},
            "indicators": {"type": "object", "properties": {name: {"type": ["number", "null"], "minimum": 0, "maximum": 1} for names in DIMENSIONS.values() for name in names}, "required": [name for names in DIMENSIONS.values() for name in names], "additionalProperties": False},
            "dimensions": {"type": "object", "properties": {dimension: {"type": "object", "required": ["score", "valid_indicator_count", "maximum_indicator_count", "coverage_pct", "included_indicators", "excluded_indicators", "missing_or_unresolved_reasons", "coverage_warnings", "mathematically_calculable", "authorized_for_live_assessment"], "properties": {"score": {"type": ["number", "null"], "minimum": 0, "maximum": 1}, "valid_indicator_count": {"type": "integer", "minimum": 0, "maximum": len(indicators)}, "maximum_indicator_count": {"const": len(indicators)}, "coverage_pct": {"type": "number", "minimum": 0, "maximum": 100}, "included_indicators": {"type": "array", "items": {"type": "string"}}, "excluded_indicators": {"type": "array", "items": {"type": "string"}}, "missing_or_unresolved_reasons": {"type": "object"}, "coverage_warnings": {"type": "array", "items": {"type": "string"}}, "mathematically_calculable": {"type": "boolean"}, "authorized_for_live_assessment": {"type": "boolean"}}, "additionalProperties": False} for dimension, indicators in DIMENSIONS.items()}, "required": list(DIMENSIONS), "additionalProperties": False},
            "validation_errors": {"type": "array", "items": {"type": "object", "required": ["code", "question_id"], "properties": {"code": {"type": "string"}, "question_id": {"type": "string"}}, "additionalProperties": False}},
            "unresolved_indicators": {"type": "object", "additionalProperties": {"type": "string"}},
            "assessment_readiness": {"enum": ["READY_FOR_RESEARCH_SCORING", "BLOCKED"]},
            "profile_assignment_permitted": {"type": "boolean"},
            "assessment_block_reasons": {"type": "array", "items": {"type": "string"}},
        },
        "additionalProperties": True,
    }


def _blockers() -> pd.DataFrame:
    return pd.DataFrame([
        {"blocker_id": "B01", "blocker": "account_fin is a published constructed indicator, not a direct account yes/no item.", "stage20_status": "CONSTRUCTION_PARTIALLY_IMPLEMENTED; ROUTE_AND_PARITY_GATE_REMAINS", "evidence": "AD_2024.R acc24fin uses I24 and nine source items. Conditional component parents include government support/pension, wage receipt, agricultural-sale receipt, utility payment and cash-mode follow-ups. Component values and route states are absent from the labeled training cohort.", "next_action": "Complete route-aware scoring for structurally not-asked source components, verify all item wording/routes for the relevant country/wave, then independently parity-check respondent-level official components."},
        {"blocker_id": "B02", "blocker": "FIN25E2/FIN26A/FIN26B historical route parents are missing.", "stage20_status": "HISTORICAL_ROUTE_UNRESOLVED; PROSPECTIVE_ROUTE_SPECIFIED", "evidence": "Historical route is FIN1=Yes OR FIN2=Yes OR WP19480_R=Yes; FIN1 and WP19480_R are absent from training data.", "next_action": "Do not infer historical parents. Collect them prospectively and retain historical route uncertainty in model evidence."},
        {"blocker_id": "B03", "blocker": "CON23 questionnaire universe conflicts with observed training coverage.", "stage20_status": "UNRESOLVED_AND_GATED", "evidence": "Official questionnaire says total sample, while the labeled cohort has responses only among phone owners in module-covered economies.", "next_action": "Obtain authoritative universe/module clarification and resolve construct compatibility before live scoring."},
        {"blocker_id": "B04", "blocker": "Published saved construct is not fully route-state reproducible from training data.", "stage20_status": "UNRESOLVED_FOR_LIVE_SCORING", "evidence": "FIN17A/B/C/F and FIN18 plus WP19480_R and M24 economy/wave availability are needed; the labeled cohort does not carry all route inputs.", "next_action": "Collect route-complete savings items and version the official M24 map; reconstruct and test against independent published outputs."},
        {"blocker_id": "B05", "blocker": "FIN24A local benchmark is not resolved for Sri Lanka.", "stage20_status": "UNRESOLVED_AND_GATED", "evidence": "Official Sri Lanka record specifies an insertion of 1/20 local GNI per capita but does not state the concrete amount in available evidence.", "next_action": "Obtain the official Sri Lanka questionnaire insertion, currency and benchmark/version record; do not invent an amount."},
        {"blocker_id": "B06", "blocker": "Selection bias and response-process validity are not established.", "stage20_status": "FIELD_PILOT_REQUIRED", "evidence": "Stage 19 is descriptive and does not establish representativeness or validated profiles.", "next_action": "Conduct a documented field pilot and response-process/measurement validation."},
        {"blocker_id": "B07", "blocker": "Training-to-form parity remains incomplete for constructed and gated indicators.", "stage20_status": "UNRESOLVED_CONTRACT_MISMATCH", "evidence": "Published account_fin/saved, historical route gaps, CON23 universe and FIN24A localization remain unresolved.", "next_action": "Resolve upstream sources and reconstruct a cohort with the versioned form transformation before profile assignment."},
        {"blocker_id": "B08", "blocker": "Research profiles, MLP/SHAP and recommendation references lack external acceptance.", "stage20_status": "RESEARCH_ONLY", "evidence": "Existing Stage 18 readiness report: research stages are candidate evidence only and do not authorize production profiles or recommendations.", "next_action": "Independent model, compliance, operational and field validation; preserve human decision authority."},
    ])


def _write_reports() -> dict[str, Any]:
    cohort = require_dataset()
    if len(cohort) != 44_116:
        raise ValueError(f"Frozen research cohort row count changed: {len(cohort)}")
    items = build_questionnaire_items()
    questionnaire = {
        "questionnaire_version": contract.QUESTIONNAIRE_VERSION,
        "assessment_contract_version": contract.ASSESSMENT_CONTRACT_VERSION,
        "research_version": "component02_direct_source_kmeans_stage2oai_accountproxy_v1",
        "fixed_indicators": [name for variables in DIMENSIONS.values() for name in variables],
        "dimensions": {name: list(variables) for name, variables in DIMENSIONS.items()},
        "scoring": {"method": "unweighted arithmetic mean of valid mapped indicators", "minimum_valid_per_dimension": 1, "range": [0, 1], "missing_policy": "no imputation; no automatic negative for unanswered/not-asked"},
        "items": items,
        "live_use_status": "BLOCKED",
        "source_evidence": [
            "World Bank Global Findex 2025 English questionnaire and codebook.",
            "World Bank public extracted_public_code/AD_2024.R; local construct lists and acc24fin implementation.",
            "World Bank Sri Lanka 2024 microdata record for fin24a; amount remains an insertion, not disclosed numeric evidence.",
        ],
    }
    (REPORT_DIR / "20_applicant_questionnaire_specification.json").write_text(json.dumps(questionnaire, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pd.DataFrame(items).to_csv(REPORT_DIR / "20_applicant_questionnaire_mapping.csv", index=False, encoding="utf-8-sig")

    route_rows = [
        {"parent_question": "con1", "child_question": "con9, con12, con18, con21", "prospective_rule": "Ask when CON1=Yes.", "historical_training_route_status": "Verified for these routed items", "not_asked_policy": "Structural not-asked only if parent says No; never score as No."},
        {"parent_question": "con18", "child_question": "con19", "prospective_rule": "Ask when CON18=Yes.", "historical_training_route_status": "Verified", "not_asked_policy": "Structural not-asked only if CON18=No."},
        {"parent_question": "con24", "child_question": "con25", "prospective_rule": "Ask when CON24=No per documented derivation; preserve source codes 3/4 as unresolved non-substantive routes.", "historical_training_route_status": "Source route available", "not_asked_policy": "Only CON24=Yes gives a structural skip; other unresolved parents do not imply No."},
        {"parent_question": "fin1 OR fin2 OR wp19480_r", "child_question": "fin25e2, fin26a, fin26b", "prospective_rule": "Ask when any parent is Yes; skip only when all three are substantively No.", "historical_training_route_status": "Unresolved: FIN1 and WP19480_R absent", "not_asked_policy": "Unknown/refused parent leaves eligibility unresolved; no negative inference."},
        {"parent_question": "wp19480_r AND official M24 metadata", "child_question": "fin17b", "prospective_rule": "Ask if applicant has mobile money and FIN17B is in scope for the country/wave.", "historical_training_route_status": "Unresolved: parent/availability not fully present", "not_asked_policy": "Unknown availability or parent remains unresolved."},
        {"parent_question": "fin17a OR fin17b", "child_question": "fin17f", "prospective_rule": "Ask if FIN17A=No and FIN17B=No, following the documented route; retain route provenance.", "historical_training_route_status": "Partially unresolved", "not_asked_policy": "Do not infer No from skipped response."},
        {"parent_question": "fin17a, fin17b, fin17c, fin17f", "child_question": "fin18", "prospective_rule": "Ask when preceding savings items are not Yes, following official route/state instructions.", "historical_training_route_status": "Partially unresolved", "not_asked_policy": "Unknown predecessor state leaves route unresolved."},
        {"parent_question": "fin24", "child_question": "fin24a", "prospective_rule": "Ask when FIN24 code is 1 through 6.", "historical_training_route_status": "Historical route checked; amount localization unresolved", "not_asked_policy": "FIN24=7/DK/refusal does not authorize a scored FIN24A response."},
        {"parent_question": "Questionnaire universe clarification", "child_question": "con23", "prospective_rule": "Do not authorize collection/scoring until source universe conflict is resolved.", "historical_training_route_status": "Unresolved source universe conflict", "not_asked_policy": "Not asked is not No."},
    ]
    pd.DataFrame(route_rows).to_csv(REPORT_DIR / "20_questionnaire_conditional_routing.csv", index=False, encoding="utf-8-sig")

    transformation_rows = []
    for dimension, indicators in DIMENSIONS.items():
        for indicator in indicators:
            status, note = contract.INDICATOR_STATUS[indicator]
        transformation_rows.append({"indicator": indicator, "dimension": dimension, "source_question_ids": next(item["question_id"] for item in items if item["source_variable"] == indicator) if indicator not in {"internet_use", "account_fin", "saved"} else ("con24;con25" if indicator == "internet_use" else "published construct components"), "mapping": json.dumps(RESPONSE_MAPPINGS.get(indicator, {"rule": "CON24/CON25 conservative rule" if indicator == "internet_use" else "official component construction; see resolution table"})), "status": status, "mathematical_transformation_implemented": True, "live_scoring_authorized": status == "VERIFIED", "reverse_coded": indicator in {"con21", "con23"}, "evidence_and_limitations": note})
    pd.DataFrame(transformation_rows).to_csv(REPORT_DIR / "20_indicator_transformation_contract.csv", index=False, encoding="utf-8-sig")

    constructed = pd.DataFrame([
        {"indicator": "internet_use", "construction": "CON24=Yes -> 1; CON24=No and CON25=Yes -> 1; CON24=No and CON25=No -> 0; all unresolved/non-substantive combinations -> missing.", "status": "VERIFIED", "additional_inputs": "CON24, conditional CON25", "training_parity": "Reported independently from source question codes."},
        {"indicator": "account_fin", "construction": "Official acc24fin: I24=1 and any of nine listed formal-institution account/payment source items=Yes -> 1; I24=1 and all nine substantive answers No -> 0. DK/refused/missing without a Yes stay unresolved.", "status": "CANDIDATE_COMPONENT_TRANSFORM; ROUTE_AND_EMPIRICAL_PARITY_UNRESOLVED", "additional_inputs": "FIN1/WP19548_R, FIN2/WP14888_R, WP19516_R, WP19508_R, WP19523_R, WP21389_R, WP21385_R, WP19504_R, WP21393_R; route parents WP21386, WP19515, WP19507, WP19522, WP21388_R, WP21384_R, WP21392_R, WP14940; plus official I24 country/wave map.", "training_parity": "Component responses absent from labeled cohort; no self-comparison to published account_fin."},
        {"indicator": "saved", "construction": "Route-aware existing research construction using FIN17A/B/C/F, FIN18, WP19480_R and M24 availability. Incomplete or non-substantive routes remain unresolved.", "status": "TRANSFORMATION_IMPLEMENTED; EMPIRICAL_TRAINING_PARITY_UNVERIFIED", "additional_inputs": "FIN17A/B/C/F, FIN18, WP19480_R, official M24 country/wave availability and route evidence.", "training_parity": "Only independently reconstructable cases are compared; unresolved routes are counted and not imputed."},
    ])
    constructed.to_csv(REPORT_DIR / "20_constructed_indicator_resolution.csv", index=False, encoding="utf-8-sig")

    localization = pd.DataFrame([{"country": "Sri Lanka", "country_code": "LKA", "currency": None, "benchmark_amount": None, "benchmark_identifier": "1/20 of local GNI per capita (FIN24A insertion)", "reference_period": "Next 30 days", "difficulty_categories": "Very difficult; somewhat difficult; not difficult at all", "evidence_source": "World Bank Global Findex 2025 Sri Lanka microdata variable fin24a (WP21377_R); public record shows insertion text, not numeric amount.", "verification_status": "UNRESOLVED_AMOUNT_AND_CURRENCY", "live_scoring_permitted": False}])
    localization.to_csv(REPORT_DIR / "20_fin24a_localization_status.csv", index=False, encoding="utf-8-sig")

    parity = _parity_table(cohort)
    dim_parity = _dimension_parity(cohort, parity)
    parity.to_csv(REPORT_DIR / "20_training_form_indicator_parity.csv", index=False, encoding="utf-8-sig")
    dim_parity.to_csv(REPORT_DIR / "20_training_form_dimension_parity.csv", index=False, encoding="utf-8-sig")

    request_schema = _request_schema()
    response_schema = _response_schema()
    request_path = PACKAGE_DIR / "20_candidate_request.schema.json"
    response_path = PACKAGE_DIR / "20_candidate_response.schema.json"
    request_path.write_text(json.dumps(request_schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    response_path.write_text(json.dumps(response_schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    blockers = _blockers()
    blockers.to_csv(REPORT_DIR / "20_remaining_blockers.csv", index=False, encoding="utf-8-sig")

    n_full = int((parity["exact_parity_established"] == True).sum())
    verified_statuses = {"VERIFIED", "VERIFIED_PROSPECTIVE_ROUTE_ONLY"}
    verified_n = sum(contract.INDICATOR_STATUS[name][0] in verified_statuses for names in DIMENSIONS.values() for name in names)
    partially_or_unresolved = 16 - verified_n
    readiness = {
        "assessment_contract_version": contract.ASSESSMENT_CONTRACT_VERSION,
        "questionnaire_version": contract.QUESTIONNAIRE_VERSION,
        "questionnaire_item_count": len(items),
        "fixed_indicator_count": 16,
        "verified_or_prospective_route_verified_indicator_transformations": verified_n,
        "partially_verified_or_unresolved_indicator_transformations": partially_or_unresolved,
        "fully_exact_indicator_parity_count": n_full,
        "indicator_parity_rows": parity.to_dict(orient="records"),
        "dimension_parity_rows": dim_parity.to_dict(orient="records"),
        "live_applicant_assessment_ready": False,
        "profile_assignment_permitted": False,
        "reasons_blocked": sorted(blockers["stage20_status"].dropna().unique().tolist()),
        "no_dataset_or_model_artifact_modified": True,
    }
    (REPORT_DIR / "20_assessment_readiness_status.json").write_text(json.dumps(_json_safe(readiness), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Stage 20 - Applicant Questionnaire and Training-to-Form Feature Contract", "",
        f"Questionnaire version: `{contract.QUESTIONNAIRE_VERSION}`. Feature contract version: `{contract.ASSESSMENT_CONTRACT_VERSION}`.", "",
        "## Contract scope", "",
        f"The questionnaire contains {len(items)} source and supporting items. It preserves the fixed 16 indicators and five dimensions. Candidate input transformation is research-only. It does not approve profiles, SHAP results, recommendations, or loan decisions.", "",
        f"Indicator disposition: {verified_n} verified or prospectively route-specified transformations and {partially_or_unresolved} partial/unresolved transformations. The research output still uses K=4 as primary; Stage 20 does not refit it.", "",
        "## Transformation evidence", "",
        "Direct mappings use the existing Stage 12 RESPONSE_MAPPINGS. `internet_use` follows the frozen CON24/CON25 conservative rule. CON21 and CON23 use the specified reverse mapping only when a substantive answer exists. Missing, refused, don't-know and structurally not-asked states are retained and never auto-scored as No.", "",
        "`account_fin` is not a direct account question. The World Bank AD_2024.R acc24fin definition uses I24 module availability and nine source responses. Those component responses are absent from the labeled training cohort, so this contract leaves account_fin unresolved and does not compare the published output with itself. `saved` likewise remains gated on full FIN17/FIN18 route-state inputs and official M24 availability.", "",
        "The prospective FIN25/FIN26 route is specified as FIN1=Yes OR FIN2=Yes OR WP19480_R=Yes. Historical eligibility remains unresolved because the training dataset lacks FIN1 and WP19480_R. No missing historical parent was inferred.", "",
        "CON23 remains gated: its questionnaire universe says total sample, but observed training coverage is limited to phone owners in module-covered economies. FIN24A remains gated: the official Sri Lanka record uses a 1/20 local GNI per capita insertion, but the concrete amount/currency evidence was not available here.", "",
        "## Training-to-form parity", "",
        f"Per-indicator mapped values are compared from source question codes, not by copying the published `indicator_*` result into the applicant transform. {n_full} indicators satisfy the strict exact-parity flag over every cohort row. See `20_training_form_indicator_parity.csv` for comparable counts, mismatches, missingness agreement and unresolved route counts.", "",
        "Dimension scores are rebuilt from the independently mapped source codes where every dimension input is available. Score comparison counts, maximum/mean absolute differences, matches, mismatches and unverifiable rows are in `20_training_form_dimension_parity.csv`. Historical routing/universe parity is distinguished from numeric mapping parity.", "",
        "## Scoring and readiness", "",
        "The dimension method remains the frozen equal-item mean with minimum one valid indicator and [0,1] range. The response includes the score, valid count, maximum count, coverage percent, included/excluded indicators, reasons and warnings. Mathematical score availability is separate from live authorization. Profile assignment is fail-closed while unresolved indicators or validation errors remain.", "",
        "The candidate request/response schemas are separate from existing package contracts and do not alter production API behavior. The request carries questionnaire/country/module/localization metadata and response provenance.", "",
        "## Remaining limitations", "",
        "- No field validation, response-process testing, construct validation or representativeness claim is made.",
        "- The 44,116 cohort, 16 indicators, K=4 solution and model artifacts were not changed or refit.",
        "- account_fin and saved cannot be certified for live parity with the available labeled source data.",
        "- FIN24A localized threshold and CON23 universe require authoritative resolution.",
        "- Historical digital-use routing remains unverifiable even though a prospective route is specified.",
        "- Pipeline status: **not ready for live applicant assessment**.", "",
        "## Evidence references", "",
        "- Repository: `outputs/financial_inclusion/reports/61_component02_accountproxy_v1/12_*`, `18_*`, and `19_*` reports.",
        "- Repository: `data/financial_inclusion/reference/world_bank_source_materials/extracted_public_code/AD_2024.R` and local Global Findex 2025 questionnaires/codebook.",
        "- World Bank Global Findex 2025 questionnaire and microdata record; the public Sri Lanka FIN24A description specifies the local GNI insertion, without exposing its numeric amount.",
    ]
    (REPORT_DIR / "20_applicant_feature_contract_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return readiness


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def main() -> None:
    result = _write_reports()
    print(json.dumps({key: result[key] for key in ["questionnaire_item_count", "fixed_indicator_count", "verified_or_prospective_route_verified_indicator_transformations", "partially_verified_or_unresolved_indicator_transformations", "fully_exact_indicator_parity_count", "live_applicant_assessment_ready", "profile_assignment_permitted"]}, indent=2))


if __name__ == "__main__":
    main()
