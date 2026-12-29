"""Generate the Stage 2O-AG Component 02 input-contract decision reports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (
    ROOT
    / "data"
    / "financial_inclusion"
    / "raw"
    / "findex_microdata_2025_labelled_update112425.csv"
)
REPORT_DIR = (
    ROOT
    / "outputs"
    / "financial_inclusion"
    / "reports"
    / "54_component02_final_input_contract_decision"
)

VARIABLES = [
    {
        "variable": "con1",
        "dimension": "Digital Connectivity (context only)",
        "definition": "Has a mobile phone used to make and receive personal calls.",
        "input_type": "Direct questionnaire response; not scored.",
        "source_items": "CON1",
        "formula_status": "Direct item; no construction.",
        "verified_formula": "Retain the source response code.",
        "unverified_formula": "",
        "routing": "Total sample.",
        "missing_inputs": "",
        "direct_question": "Use the source CON1 wording and codes 1/2/3/4.",
        "semantic_status": "Direct source response.",
        "scenario_a_status": "Available as contextual input; excluded from scoring.",
    },
    {
        "variable": "internet_use",
        "dimension": "Digital Connectivity",
        "definition": "Used the internet in the past three months (including use in the past seven days).",
        "input_type": "Constructed binary indicator from direct items.",
        "source_items": "CON24; CON25",
        "formula_status": "Verified in prior Stage 2O-W/X raw reconciliation.",
        "verified_formula": "1 if CON24=1 or routed CON25=1; 0 only for an evidenced negative path; preserve nonresponse states.",
        "unverified_formula": "No unresolved formula reported; the new bank questionnaire still needs source-state handling.",
        "routing": "CON24 total sample; ask CON25 when CON24 is 2, 3, or 4.",
        "missing_inputs": "",
        "direct_question": "Collect CON24 and routed CON25; derive internet_use rather than asking a single final yes/no.",
        "semantic_status": "The source items and approved output construction are known; a single direct final question is not the input contract.",
        "scenario_a_status": "Reproducible if both source responses and their distinct states are retained.",
    },
    {
        "variable": "con9",
        "dimension": "Digital Connectivity",
        "definition": "Type of mobile phone used most.",
        "input_type": "Direct questionnaire response.",
        "source_items": "CON9",
        "formula_status": "Direct item; no construction.",
        "verified_formula": "Retain source codes 1/2/8/9.",
        "unverified_formula": "",
        "routing": "Ask if CON1=1.",
        "missing_inputs": "",
        "direct_question": "Use the source CON9 wording, including smartphone/basic text phone response meanings.",
        "semantic_status": "Direct source response.",
        "scenario_a_status": "Reproducible for this input when asked under the source route.",
    },
    {
        "variable": "con12",
        "dimension": "Digital Connectivity",
        "definition": "Frequency of mobile-phone use.",
        "input_type": "Direct questionnaire response.",
        "source_items": "CON12",
        "formula_status": "Direct item; no construction.",
        "verified_formula": "Retain source codes 1/2/3/4/7/8/9.",
        "unverified_formula": "",
        "routing": "Ask if CON1=1.",
        "missing_inputs": "",
        "direct_question": "Use the source CON12 frequency wording and response meanings.",
        "semantic_status": "Direct source response.",
        "scenario_a_status": "Reproducible for this input when asked under the source route.",
    },
    {
        "variable": "account",
        "dimension": "Financial Access",
        "definition": "Has an account at a financial institution, a mobile money account, or both.",
        "input_type": "Constructed binary indicator.",
        "source_items": "acc24any; acc24fin; acc24mob; i24; m24; financial-institution, card, mobile-account and marginal payment signals.",
        "formula_status": "Official construction documented in the prior source-recovery register; labelled-output equality is not source-input reconstruction.",
        "verified_formula": "acc24any=1 if acc24fin=1 or acc24mob=1; 0 under the documented eligibility/negative branches; otherwise NA.",
        "unverified_formula": "Exact source-side measurement cannot be recreated from the available labelled columns and direct ownership alone does not capture all documented marginal signals.",
        "routing": "Depends on financial-institution/mobile eligibility and source account/payment questions.",
        "missing_inputs": "i24, m24, fin1 and source account/payment components are not all present in the labelled CSV.",
        "direct_question": "An account-ownership question is a candidate only; do not map its answer directly to account without validating source coverage and construction.",
        "semantic_status": "High-level label is askable; exact constructed indicator equivalence is unproven.",
        "scenario_a_status": "Not reproducible from the current assessment contract.",
    },
    {
        "variable": "account_mob",
        "dimension": "Financial Access",
        "definition": "Has a mobile money account; the codebook operational definition includes past-year mobile-money use for bills or sending/receiving money and specified payment-receipt signals.",
        "input_type": "Constructed binary indicator.",
        "source_items": "FIN12 filtered response; FIN34B, FIN39B, FIN43B payment-receipt signals; m24.",
        "formula_status": "Official formula documented in prior source-recovery reports; required component inputs are incomplete.",
        "verified_formula": "1 when eligible and a listed mobile-account/payment signal is positive; 0 when eligible and none is positive; otherwise NA.",
        "unverified_formula": "A direct question asking only whether the customer owns a mobile-money account would not necessarily capture the documented use and marginal-payment signals.",
        "routing": "Mobile-money module eligibility; FIN34B follows wage receipt, FIN39B follows government receipt, and FIN43B follows agricultural-payment receipt.",
        "missing_inputs": "FIN12 and m24 are not present in the labelled CSV; the labelled outputs do not expose all underlying WP inputs.",
        "direct_question": "Do not substitute a simple account-ownership response; collect the official source items and construct only after the complete recipe is approved.",
        "semantic_status": "Direct ownership is not established as equivalent to the codebook's operational definition.",
        "scenario_a_status": "Not reproducible from the current assessment contract.",
    },
    {
        "variable": "fin2",
        "dimension": "Financial Access",
        "definition": "Personally has an ATM/debit card.",
        "input_type": "Direct questionnaire response.",
        "source_items": "FIN2",
        "formula_status": "Direct item; no construction.",
        "verified_formula": "Retain source codes 1/2/3/4.",
        "unverified_formula": "",
        "routing": "Total sample.",
        "missing_inputs": "",
        "direct_question": "Use source FIN2 wording and distinguish yes, no, don't know, and refused.",
        "semantic_status": "Direct source response.",
        "scenario_a_status": "Reproducible for this input when the original response code is retained.",
    },
    {
        "variable": "anydigpayment",
        "dimension": "Digital Financial Usage",
        "definition": "Made or received a digital payment, across specified account, card, phone, merchant, bill, remittance, wage, transfer, pension and agriculture channels.",
        "input_type": "Constructed binary indicator with survey-version branch.",
        "source_items": "FIN3, FIN12, FIN25E_2, FIN26/27, FIN28/29, FIN30/31, FIN32/34, FIN37/38/39, FIN42/43; findex_q.",
        "formula_status": "Official construction documented in prior source-recovery reports; complete source inputs/version flag are unavailable.",
        "verified_formula": "For the documented Q5 branch, the formula uses specified made-payment/FIN3/merchant evidence; otherwise it uses the documented digital-payment construction.",
        "unverified_formula": "Exact full respondent-level reconstruction is not possible from the labelled CSV; the Q5/version route cannot be selected without findex_q.",
        "routing": "Multiple questionnaire modules and conditional routes; Q5 abbreviated questionnaire has a separate construction branch.",
        "missing_inputs": "findex_q, FIN12, and internal eligibility/module inputs are absent; labelled questionnaire components alone do not reproduce the official versioned macro.",
        "direct_question": "A broad yes/no question is not a substitute for the composite. Collect source components and preserve questionnaire-version routing.",
        "semantic_status": "A broad final concept can be asked, but it does not establish equivalence to the specified composite.",
        "scenario_a_status": "Not reproducible from the current assessment contract.",
    },
    {
        "variable": "pay_utilities",
        "dimension": "Digital Financial Usage",
        "definition": "Utility payment method: account, cash only, another method, no utility payment, or don't know/refused.",
        "input_type": "Constructed five-category variable.",
        "source_items": "FIN30; FIN31A-D; i24/m24 eligibility inputs.",
        "formula_status": "Official category/macro logic documented in prior source-recovery reports; output-level source-input reconciliation is incomplete.",
        "verified_formula": "Priority order: digital=1; else cash-only=2; else any payment=3; else no payment=4; DK/refusal=5; otherwise NA.",
        "unverified_formula": "Complete reconstruction and source route cannot be guaranteed without all eligibility and nested method inputs.",
        "routing": "FIN30 total sample; FIN31 method follow-ups when FIN30=1, with additional documented nested routes.",
        "missing_inputs": "i24/m24 eligibility fields are absent; respondent-level missing versus not-asked states are not recoverable from NaN alone.",
        "direct_question": "Use FIN30 and routed FIN31A-D source questions, then apply the verified construction. Do not ask only a category-label question for original-model scoring.",
        "semantic_status": "Question-level reconstruction is plausible from known source items, but not validated as an individual-level bank-form equivalence.",
        "scenario_a_status": "Requires source-item collection, full route states, and construction validation.",
    },
    {
        "variable": "receive_wages",
        "dimension": "Digital Financial Usage",
        "definition": "Wage received into an account, cash only, via another method, not received, or don't know/refused (codes 1-5).",
        "input_type": "Constructed five-category variable.",
        "source_items": "FIN32; FIN34A-D; ts_wg_dig; ts_wg_cashonly; ts_wg_any.",
        "formula_status": "BLOCKED: official ts_wg_* macro definitions remain unavailable in the Stage 2O-Z baseline.",
        "verified_formula": "Final category precedence is documented in the prior register: digital, cash-only, other receipt, no receipt from FIN32, then DK/refusal.",
        "unverified_formula": "Exact meanings, precedence, and eligibility rules inside ts_wg_dig/ts_wg_cashonly/ts_wg_any are unknown.",
        "routing": "FIN32 total sample; FIN34 follow-ups after FIN32=1, with chained routes for some FIN34 items.",
        "missing_inputs": "Official macro definitions and any hidden eligibility/source fields are unavailable.",
        "direct_question": "Do not score a direct five-category answer. Preserve separate raw FIN32/FIN34 responses only in an explicitly non-scoring research capture after approved wording/routing.",
        "semantic_status": "Category labels alone cannot prove equivalence; mixed methods and macro precedence are unresolved.",
        "scenario_a_status": "BLOCKED; do not map direct final categories into the original scorer.",
    },
    {
        "variable": "receive_transfers",
        "dimension": "Digital Financial Usage",
        "definition": "Government transfer received into an account, cash only, via another method, not received, or don't know/refused (codes 1-5).",
        "input_type": "Constructed five-category variable.",
        "source_items": "FIN37; FIN38; FIN39A-D; ts_gt_dig; ts_gt_cashonly; ts_gt_any.",
        "formula_status": "BLOCKED: official ts_gt_* macro definitions remain unavailable in the Stage 2O-Z baseline.",
        "verified_formula": "Final category precedence is documented in the prior register: digital, cash-only, other receipt, no receipt from FIN37, then DK/refusal.",
        "unverified_formula": "Exact meanings, precedence, and eligibility rules inside ts_gt_dig/ts_gt_cashonly/ts_gt_any are unknown.",
        "routing": "FIN37/FIN38 total sample; FIN39 follow-ups if either source receipt response is yes, with chained routes for some FIN39 items.",
        "missing_inputs": "Official macro definitions and any hidden eligibility/source fields are unavailable.",
        "direct_question": "Do not score a direct five-category answer. Preserve separate raw FIN37/FIN38/FIN39 responses only in explicitly non-scoring research capture after approved wording/routing.",
        "semantic_status": "Category labels alone cannot prove equivalence; mixed methods and macro precedence are unresolved.",
        "scenario_a_status": "BLOCKED; do not map direct final categories into the original scorer.",
    },
    {
        "variable": "domestic_remittances",
        "dimension": "Digital Financial Usage",
        "definition": "Sent or received domestic remittances via an account, via other methods, not sent/received, or don't know/refused.",
        "input_type": "Constructed four-category variable.",
        "source_items": "FH1; FIN28; FH2; FIN29; findex_q; source-specific filters.",
        "formula_status": "Official construction documented in prior source-recovery reports; complete raw input reconstruction is unavailable.",
        "verified_formula": "Codebook categories are 1 account, 2 other methods, 3 none, 4 DK/refusal; prior register documents the digital/any and survey-version branches.",
        "unverified_formula": "Complete original-questionnaire universe and version selection cannot be reconstructed from the available labelled fields.",
        "routing": "Send and receive items have separate source routes; some questions are filtered; source logic depends on questionnaire version.",
        "missing_inputs": "findex_q and some original source/eligibility fields are absent.",
        "direct_question": "Collect separate sent/received source items and apply the approved formula; do not collapse mixed sending/receiving modes through an unvalidated single-category answer.",
        "semantic_status": "The final concept is askable, but a single direct category does not establish the original construction.",
        "scenario_a_status": "Requires source-item collection, route/version states, and validation.",
    },
    {
        "variable": "con18",
        "dimension": "Digital Safety",
        "definition": "Whether the respondent's mobile phone has a lock.",
        "input_type": "Direct questionnaire response.",
        "source_items": "CON18",
        "formula_status": "Direct item; no construction.",
        "verified_formula": "Retain source codes 1/2/8/9.",
        "unverified_formula": "",
        "routing": "Ask if CON1=1.",
        "missing_inputs": "",
        "direct_question": "Use source CON18 wording; never request the PIN, password, or biometric credential.",
        "semantic_status": "Direct source response.",
        "scenario_a_status": "Reproducible for this input when asked under the source route.",
    },
    {
        "variable": "con19",
        "dimension": "Digital Safety",
        "definition": "Can change the phone PIN/password without help.",
        "input_type": "Direct questionnaire response.",
        "source_items": "CON19",
        "formula_status": "Direct item; no construction.",
        "verified_formula": "Retain source codes 1/2/8/9.",
        "unverified_formula": "",
        "routing": "Ask only if CON18=1.",
        "missing_inputs": "",
        "direct_question": "Use source CON19 wording; never request the PIN or password itself.",
        "semantic_status": "Direct source response.",
        "scenario_a_status": "Reproducible for this input when asked under the source route.",
    },
    {
        "variable": "con21",
        "dimension": "Digital Safety",
        "definition": "Received a call/text from an unknown person asking for money in the past 12 months.",
        "input_type": "Direct questionnaire response.",
        "source_items": "CON21",
        "formula_status": "Direct item; no construction.",
        "verified_formula": "Retain source codes 1/2/8/9.",
        "unverified_formula": "",
        "routing": "Ask if CON1=1.",
        "missing_inputs": "",
        "direct_question": "Use source CON21 wording and preserve refusal/DK.",
        "semantic_status": "Direct source response.",
        "scenario_a_status": "Reproducible for this input when asked under the source route.",
    },
    {
        "variable": "con23",
        "dimension": "Digital Safety",
        "definition": "Received unwanted/offensive messages, photos, or videos on the phone in the past 12 months.",
        "input_type": "Direct questionnaire response.",
        "source_items": "CON23",
        "formula_status": "Direct item; no construction.",
        "verified_formula": "Retain source codes 1/2/8/9.",
        "unverified_formula": "",
        "routing": "Ask if CON1=1.",
        "missing_inputs": "",
        "direct_question": "Use source CON23 wording; do not request message content.",
        "semantic_status": "Direct source response.",
        "scenario_a_status": "Reproducible for this input when asked under the source route.",
    },
    {
        "variable": "saved",
        "dimension": "Financial Resilience",
        "definition": "Personally saved or set aside money in the past year, including formal, mobile-money, informal-group/person, or other-purpose saving.",
        "input_type": "Constructed binary indicator.",
        "source_items": "FIN17A/B/C/F; FIN18; 2024 survey-wave/source coverage.",
        "formula_status": "Official construction documented and output-reconciled on 102,954 observed rows with zero mismatches; 41,136 target values remain missing.",
        "verified_formula": "For the documented 2024 coverage, 1 if any of the listed saving items is positive; 0 for eligible covered records with no positive item; otherwise NA.",
        "unverified_formula": "A single aggregate self-report has not been validated against the source-item construction for bank customers or other survey versions.",
        "routing": "FIN17B is filtered; FIN18 is asked only after the specified other saving channels are negative; coverage/version matters.",
        "missing_inputs": "Questionnaire-version/coverage and separate item response states cannot be fully distinguished from the labelled output.",
        "direct_question": "An aggregate saving question can preserve the broad concept, but collect the source items for original-model compatibility.",
        "semantic_status": "Broad meaning is directly expressible; measurement equivalence and coverage are not established.",
        "scenario_a_status": "Requires source-item collection or a documented bridge validation; not reproducible from a single direct answer now.",
    },
    {
        "variable": "fin24a",
        "dimension": "Financial Resilience",
        "definition": "Difficulty raising emergency funds in the next 30 days.",
        "input_type": "Direct questionnaire response.",
        "source_items": "FIN24 (eligibility); FIN24A",
        "formula_status": "Direct item; no construction.",
        "verified_formula": "Retain codes 1/2/3/4/5; scorer maps substantive difficulty responses only.",
        "unverified_formula": "",
        "routing": "Ask only if FIN24 indicates a source from which emergency funds could be raised (codes 1-6).",
        "missing_inputs": "",
        "direct_question": "Use source FIN24A wording and its exact parent route.",
        "semantic_status": "Direct source response with conditional eligibility.",
        "scenario_a_status": "Reproducible for this input when FIN24 route and response state are recorded.",
    },
    {
        "variable": "fin24b",
        "dimension": "Financial Resilience",
        "definition": "How long the household could cover expenses if its main income source were lost.",
        "input_type": "Direct questionnaire response.",
        "source_items": "FIN24B",
        "formula_status": "Direct item; no construction.",
        "verified_formula": "Retain codes 1/2/3/4/5/6; scorer maps its approved substantive subset.",
        "unverified_formula": "",
        "routing": "Codebook total sample; preserve all non-substantive states separately.",
        "missing_inputs": "",
        "direct_question": "Use source FIN24B wording and exact duration categories.",
        "semantic_status": "Direct source response.",
        "scenario_a_status": "Reproducible for this input when the original response code is retained.",
    },
]

DOMAINS = {
    "con1": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "internet_use": {0: "No", 1: "Yes"},
    "con9": {1: "Smartphone", 2: "Basic text phone", 8: "Don't know", 9: "Refused"},
    "con12": {1: "Daily", 2: "Weekly", 3: "Monthly", 4: "Less than monthly", 7: "Never", 8: "Don't know", 9: "Refused"},
    "account": {0: "No account", 1: "Has account"},
    "account_mob": {0: "No mobile money account", 1: "Has mobile money account"},
    "fin2": {1: "Yes", 2: "No", 3: "Don't know", 4: "Refused"},
    "anydigpayment": {0: "No", 1: "Yes"},
    "pay_utilities": {1: "Account", 2: "Cash only", 3: "Other method", 4: "No utility payment", 5: "Don't know/refused"},
    "receive_wages": {1: "Into an account", 2: "Cash only", 3: "Another method", 4: "Did not receive", 5: "Don't know/refused"},
    "receive_transfers": {1: "Into an account", 2: "Cash only", 3: "Another method", 4: "Did not receive", 5: "Don't know/refused"},
    "domestic_remittances": {1: "Via an account", 2: "Other methods", 3: "Did not send/receive", 4: "Don't know/refused"},
    "con18": {1: "Yes", 2: "No", 8: "Don't know", 9: "Refused"},
    "con19": {1: "Yes, without help", 2: "No", 8: "Don't know", 9: "Refused"},
    "con21": {1: "Yes", 2: "No", 8: "Don't know", 9: "Refused"},
    "con23": {1: "Yes", 2: "No", 8: "Don't know", 9: "Refused"},
    "saved": {0: "No", 1: "Yes"},
    "fin24a": {1: "Very difficult", 2: "Somewhat difficult", 3: "Not difficult", 4: "Don't know", 5: "Refused"},
    "fin24b": {1: "Less than 2 weeks", 2: "About 1 month", 3: "About 2 months", 4: "More than 2 months", 5: "Don't know", 6: "Refused"},
}

ROUTING_COLUMNS = [
    "con1", "con24", "con25", "fin24", "fin32", "fin34a", "fin34b",
    "fin34c", "fin34d", "fin37", "fin38", "fin39a", "fin39b", "fin39c",
    "fin39d", "fin30", "fin31a", "fin31b", "fin31c", "fin31d",
    "fin17a", "fin17b", "fin17c", "fin17f", "fin18",
]
SOURCE_FIELD_CHECKS = [
    "fin1", "fin12", "i24", "m24", "findex_q", "fin3",
    "fin25e1", "fin25e2", "fin25e3", "fin25e4", "fin26a", "fin26b",
    "fin27", "fin28", "fin29", "fh1", "fh2", "fin30",
    "fin31a", "fin31b", "fin31c", "fin31d", "fin32", "fin34a",
    "fin34b", "fin34c", "fin34d", "fin37", "fin38", "fin39a",
    "fin39b", "fin39c", "fin39d", "fin42", "fin43a", "fin43b",
    "fin43c", "fin43d", "fin17a",
    "fin17b", "fin17c", "fin17f", "fin18", "fin24", "fin24a",
    "fin24b",
]

FEASIBILITY = {
    "con1": ("DIRECT_SOURCE_ITEM", "Keep as context, never score."),
    "internet_use": ("DERIVE_FROM_VERIFIED_SOURCE_ITEMS", "Keep CON24/25 and derive with approved route-aware rule."),
    "con9": ("DIRECT_SOURCE_ITEM", "Keep; condition on CON1=1."),
    "con12": ("DIRECT_SOURCE_ITEM", "Keep; condition on CON1=1."),
    "account": ("CONSTRUCTED_NOT_DIRECTLY_EQUIVALENT", "Do not map a simple ownership answer to this output."),
    "account_mob": ("CONSTRUCTED_NOT_DIRECTLY_EQUIVALENT", "Do not substitute a simple mobile-money account ownership answer."),
    "fin2": ("DIRECT_SOURCE_ITEM", "Keep."),
    "anydigpayment": ("COMPOSITE_NOT_DIRECTLY_EQUIVALENT", "Do not replace its multiple payment components/version branch with one broad yes/no."),
    "pay_utilities": ("SOURCE_ITEMS_REQUIRED", "Use FIN30 and routed FIN31A-D, retaining states and validating the known construction."),
    "receive_wages": ("BLOCKED_UNRESOLVED_MACRO", "Do not score direct final categories; collect raw source items only as non-scoring research capture."),
    "receive_transfers": ("BLOCKED_UNRESOLVED_MACRO", "Do not score direct final categories; collect raw source items only as non-scoring research capture."),
    "domestic_remittances": ("COMPOSITE_AND_VERSION_ROUTING_REQUIRED", "Collect send and receive source items; do not replace with an unvalidated single category."),
    "con18": ("DIRECT_SOURCE_ITEM", "Keep; condition on CON1=1."),
    "con19": ("DIRECT_SOURCE_ITEM", "Keep; condition on CON18=1."),
    "con21": ("DIRECT_SOURCE_ITEM", "Keep; condition on CON1=1."),
    "con23": ("DIRECT_SOURCE_ITEM", "Keep; condition on CON1=1."),
    "saved": ("CONSTRUCTED_SOURCE_ITEMS_REQUIRED", "A direct aggregate is only a candidate; original-model input requires source-item/coverage validation."),
    "fin24a": ("DIRECT_SOURCE_ITEM", "Keep; condition on FIN24 codes 1-6."),
    "fin24b": ("DIRECT_SOURCE_ITEM", "Keep; preserve DK/refusal separately."),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _value_label(variable: str, value: object) -> str:
    if pd.isna(value):
        return "MISSING_OR_NOT_ASKED_UNRESOLVED"
    try:
        code = int(value)
    except (TypeError, ValueError):
        return "UNRECOGNIZED_VALUE"
    if float(value) != code:
        return "UNRECOGNIZED_VALUE"
    return DOMAINS.get(variable, {}).get(code, "UNRECOGNIZED_CODE")


def _distribution_rows(frame: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for variable in DOMAINS:
        series = frame[variable]
        counts = series.value_counts(dropna=False)
        for value, count in counts.items():
            missing = bool(pd.isna(value))
            label = _value_label(variable, value)
            rows.append(
                {
                    "record_type": "model_variable_distribution",
                    "variable": variable,
                    "value": "MISSING" if missing else str(value),
                    "value_label": label,
                    "count": int(count),
                    "percent_of_all_rows": round(float(count) / len(frame) * 100, 4),
                    "percent_of_nonmissing": (
                        None
                        if missing or series.notna().sum() == 0
                        else round(float(count) / int(series.notna().sum()) * 100, 4)
                    ),
                    "notes": "CSV NaN does not distinguish not asked, not applicable, unanswered, or missing.",
                }
            )

    for variable in ROUTING_COLUMNS:
        if variable not in frame.columns:
            continue
        series = frame[variable]
        for value, count in series.value_counts(dropna=False).items():
            rows.append(
                {
                    "record_type": "routing_source_distribution",
                    "variable": variable,
                    "value": "MISSING" if pd.isna(value) else str(value),
                    "value_label": "MISSING_OR_NOT_ASKED_UNRESOLVED" if pd.isna(value) else "Source response code",
                    "count": int(count),
                    "percent_of_all_rows": round(float(count) / len(frame) * 100, 4),
                    "percent_of_nonmissing": (
                        None
                        if pd.isna(value) or series.notna().sum() == 0
                        else round(float(count) / int(series.notna().sum()) * 100, 4)
                    ),
                    "notes": "Source response codes are not relabelled unless the codebook/report supplies an unambiguous mapping.",
                }
            )
    return rows


def _route_rows(frame: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    def add_route(name: str, question: str, eligible: pd.Series, note: str) -> None:
        answers = frame[question].notna()
        eligible = eligible.fillna(False)
        in_scope = int(eligible.sum())
        out_scope = int((~eligible).sum())
        rows.append(
            {
                "record_type": "routing_check",
                "variable": question,
                "value": name,
                "value_label": "Observed route evidence",
                "count": in_scope,
                "percent_of_all_rows": round(in_scope / len(frame) * 100, 4),
                "percent_of_nonmissing": None,
                "notes": (
                    f"Eligible={in_scope}; eligible with value={int((eligible & answers).sum())}; "
                    f"eligible missing={int((eligible & ~answers).sum())}; "
                    f"outside route={out_scope}; outside-route values={int((~eligible & answers).sum())}. "
                    f"{note}"
                ),
            }
        )

    add_route(
        "CON25 follows CON24 in {2,3,4}",
        "con25",
        frame["con24"].isin([2, 3, 4]),
        "Observed CON24=2/3/4 count is 42,248; CON24=1 count is 101,842.",
    )
    phone = frame["con1"].eq(1)
    for question in ["con9", "con12", "con18", "con21", "con23"]:
        add_route(question + " when CON1=1", question, phone, "NaN cannot identify why an eligible response is absent.")
    add_route("CON19 when CON18=1", "con19", frame["con18"].eq(1), "The parent itself may be missing or not asked.")
    add_route(
        "FIN24A when FIN24 in 1..6",
        "fin24a",
        frame["fin24"].isin([1, 2, 3, 4, 5, 6]),
        "The labelled data contains no separate not-asked state.",
    )
    add_route("FIN31A-D when FIN30=1", "fin31a", frame["fin30"].eq(1), "Outer gate only; FIN31C/D have additional chained routes.")
    for question in ["fin31b", "fin31c", "fin31d"]:
        add_route("Outer FIN31 gate when FIN30=1", question, frame["fin30"].eq(1), "FIN31C/D have additional chained routes.")
    add_route(
        "FIN34 follow-up after FIN32=1",
        "fin34a",
        frame["fin32"].eq(1),
        "Outer gate only; later FIN34 items have documented nested routes.",
    )
    add_route(
        "FIN39 follow-up if FIN37=1 or FIN38=1",
        "fin39a",
        frame["fin37"].eq(1) | frame["fin38"].eq(1),
        "Outer gate only; later FIN39 items have documented nested routes.",
    )
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def _write_markdown_reports(summary: dict[str, object]) -> None:
    wages = """# Wage and transfer assessment decision

## Decision

Keep `receive_wages` and `receive_transfers` blocked as inputs to the original Scenario A scorer. The labelled categories are known, but category-label agreement does not establish that a bank-officer final-category response is equivalent to the World Bank constructed variables.

## Known final output categories

| Code | `receive_wages` | `receive_transfers` |
|---|---|---|
| 1 | Wage received into an account | Government transfer received into an account |
| 2 | Wage received in cash only | Government transfer received in cash only |
| 3 | Wage received via another method | Government transfer received via another method |
| 4 | Did not receive wage payment | Did not receive government transfers |
| 5 | Don't know/refused in the final output | Don't know/refused in the final output |

These are output definitions, not the upstream construction recipe. The source question universe is FIN32/FIN34A-D for wages and FIN37/FIN38/FIN39A-D for transfers. FIN34 follows FIN32=1; FIN39 follows a yes to FIN37 or FIN38, with further item routing.

## Why final-category collection is not approved

Stage 2O-Z records unresolved definitions for `ts_wg_dig`, `ts_wg_cashonly`, `ts_wg_any`, `ts_gt_dig`, `ts_gt_cashonly`, and `ts_gt_any`. Their exact input meanings, mixed-method precedence, eligibility, and missing rules therefore cannot be verified. A single answer such as “cash only” or “into an account” may not reproduce those macros. In addition, final code 5 collapses don't know and refusal; the assessment storage contract must keep those states separate, along with unanswered, missing, not asked, and not applicable.

## Required next evidence and interim handling

Obtain an authoritative formula and its complete source universe, precedence, and routing from the World Bank or a documented authorized source. Until then, do not map either direct five-category question to the model input, calculate a Scenario A score, or mark the assessment field-ready. If raw FIN32/FIN34 and FIN37/FIN38/FIN39 responses are retained for research, they must be clearly non-scoring and use approved source wording/routing.
"""
    designs = """# Component 02 input-contract design comparison

| Design | Model compatibility | Evidence-based assessment | Decision |
|---|---|---|---|
| A — Original 19-variable contract | Preserves the exact Scenario A input/dimension contract if original source questions, routes, states, and constructions are implemented. | Nine scored inputs are direct questionnaire variables; `internet_use` has a verified two-item construction. Eight other model outputs are constructed: `account`, `account_mob`, `anydigpayment`, `pay_utilities`, `receive_wages`, `receive_transfers`, `domestic_remittances`, and `saved`. The two wage/transfer macros remain blocked; labelled outputs do not expose every construction input or route. | **Recommend as the canonical research contract, not as field-ready.** Keep scoring disabled until every required construction is verified. |
| B — Direct final-variable assessment | Would accept final output codes rather than reproduce all source questions/formulas. | Codebook labels make some direct questions conceptually expressible, but `account`, `account_mob`, `anydigpayment`, utilities/remittance/saved composites and especially wages/transfers have construction, routing, eligibility, or version rules. There is no individual-level bridge validating direct answers against the original outputs. Matching categories is insufficient. | **Do not approve for original Scenario A.** It can only be a separately versioned research instrument after measurement validation. |
| C — Reduced-scope research model | Not compatible with the existing five-score K-Means/SHAP/recommendation artifacts. | Conservatively verified direct/derived scored subset: connectivity (`internet_use`, `con9`, `con12`), digital safety (`con18`, `con19`, `con21`, `con23`), resilience (`fin24a`, `fin24b`), and only `fin2` in financial access. No usage input is currently approved as a direct equivalent. The existing scorer requires at least two valid items per dimension; financial access and digital usage cannot score. | **Not automatically approved.** A research redesign would need a new feature contract, scoring validation, clustering/retraining, supervised SHAP model/retraining, and compatible recommendation/gap rules. |

## Recommendation

Choose Design A as the one stable contract for eventual compatibility with the existing research artifacts. This does not authorize frontend implementation or customer scoring. Keep the existing blocked workflow until the missing authoritative recipes and routes are supplied. Do not replace it with Design C without explicit research approval.
"""
    compatibility = """# Research model compatibility assessment

## Existing artifacts and reuse boundary

- **Scenario A scorer (`scripts/financial_inclusion/c02_stage2o_t_customer_profile_pipeline.py`)**: retains the 19 exact coded/constructed inputs, their response domains and maps, five dimension memberships, and a minimum of two valid scoring items in every dimension. `con1` is contextual and excluded from scoring. Reuse only after the 19 input values are constructed/collected under the approved contract.
- **Stage 2O-S K-Means**: the saved model expects five ordered [0,1] scores: connectivity, financial access, digital financial usage, digital safety, and financial resilience. It was trained on 46,060 respondents across 75 economies. It must not receive a reduced or redefined feature set.
- **Stage 2O-U SHAP**: explains class probabilities from the saved supervised MLP approximation of the K-Means profile labels over those same five dimension scores. It is not a causal explanation and cannot be reused unchanged for a redesigned feature space.
- **Stage 2O-V recommendations**: use validated individual dimension scores, minimum valid-item counts, positive cohort-relative gaps, existing profile metadata and the recommendation catalogue. A changed score definition invalidates the current gap/profile context.

## Compatibility conclusion

The research scorer, K-Means, SHAP MLP, and recommendation rules can remain unchanged only under Design A with source-compatible variable semantics. No model was retrained and no scoring/model code was changed for this decision.

The directly captured/derived subset does not provide all five dimensions: financial access has only FIN2; digital financial usage has no approved direct equivalent; both are below the scorer's two-valid-item minimum. Therefore the original customer profile, clustering, SHAP explanation, and recommendation pipeline cannot be run on this subset. A reduced-scope model would require a separately approved score contract and retraining/validation of the affected models and downstream references.

## Data evidence and limits

The labelled CSV contains 144,090 rows and all 19 final variables. It does not contain all source inputs, eligibility flags, or the questionnaire-version flag needed for complete construction. Output distributions and aggregate matches do not establish individual-level equivalence for a newly worded bank assessment. Missing values are not imputed; CSV missingness does not distinguish not asked, not applicable, unanswered, or other missingness.
"""
    recommendation = f"""# Final Component 02 input-contract recommendation

## Decision

**Select Design A as the canonical research/model input contract, with operational status `NOT_FIELD_READY`.** Keep the exact 19 model variables, Scenario A maps, five dimensions, and existing integrated Component 02 workflow. Do not implement new frontend fields, score customers, alter the K-Means model, or activate a reduced-scope model in this stage.

## Evidence

- Labelled CSV: {summary['row_count']:,} respondent records, {summary['column_count']} columns, all 19 final model variables present.
- The 19-variable matrix and category/missingness table are generated from that CSV without imputation. Missing values do not encode a unique survey state.
- The codebook documents final output meanings and direct questionnaire responses. Stage 2O-Y/Z reports remain the authoritative project baseline for constructions and known blockers.
- The official wage/transfer upstream macros remain unresolved. No search was repeated.
- No individual-level equivalence is inferred from matching category labels or aggregate distributions.

## Exact question-level contract for the next implementation stage

Store every response together with a state that distinguishes **answered**, **don't know**, **refused**, **not asked**, **not applicable**, and **unanswered/missing**. Preserve source codes; only map states into a final model variable through the approved source construction. Do not silently turn a skipped or missing answer into No.

### Exact current direct-question specification

The prompt text and codes below are the existing approved Component 02 schema entries; they are listed to stabilize the contract, not to implement or newly approve frontend changes.

| Source field | Prompt | Response codes | Route / contract |
|---|---|---|---|
| CON1 | Do you have a mobile phone that you use to make and receive personal calls? | 1 Yes; 2 No; 3 Don't know; 4 Refused | Total sample; contextual only, excluded from score. |
| CON9 | What type of mobile phone do you use most? | 1 Smartphone; 2 Basic text phone; 8 Don't know; 9 Refused | Ask if CON1=1. |
| CON12 | How often do you use your mobile phone? | 1 Daily; 2 Weekly; 3 Monthly; 4 Less than once a month; 7 Never; 8 Don't know; 9 Refused | Ask if CON1=1. |
| CON24 | Have you used the internet in the past 7 days? | 1 Yes; 2 No; 3 Don't know; 4 Refused | Total sample; input to `internet_use` construction. |
| CON25 | If not in the past 7 days, have you used the internet in the past 3 months? | 1 Yes; 2 No; 8 Don't know; 9 Refused | Ask only after CON24=2/3/4; not-asked is not No. |
| FIN2 | Do you have an ATM or debit card? | 1 Yes; 2 No; 3 Don't know; 4 Refused | Total sample; direct scored input. |
| CON18 | Does your mobile phone have a lock, such as a PIN, password, or fingerprint? | 1 Yes; 2 No; 8 Don't know; 9 Refused | Ask if CON1=1; never request the credential. |
| CON19 | Can you change your phone PIN or password without help? | 1 Yes, without help; 2 No; 8 Don't know; 9 Refused | Ask only if CON18=1; never request the credential. |
| CON21 | In the past 12 months, have you received a phone call or text from someone you did not know asking for money? | 1 Yes; 2 No; 8 Don't know; 9 Refused | Ask if CON1=1. |
| CON23 | In the past 12 months, have you received unwanted or offensive messages, photos, or videos on your phone? | 1 Yes; 2 No; 8 Don't know; 9 Refused | Ask if CON1=1; do not request message content. |
| FIN24 | What would be your main source of emergency money in the next 30 days? | 1 Savings; 2 Family/relatives/friends; 3 Money from working; 4 Borrowing; 5 Sale of assets; 6 Other source; 7 Could not come up with money; 8 Don't know; 9 Refused | Routing parent, not a model input. |
| FIN24A | How difficult would it be to come up with emergency money in the next 30 days? | 1 Very difficult; 2 Somewhat difficult; 3 Not difficult at all; 4 Don't know; 5 Refused | Ask only when FIN24=1..6. |
| FIN24B | If your household lost its main source of income, how long could it cover expenses? | 1 Less than two weeks; 2 About one month; 3 About two months; 4 More than two months; 5 Don't know; 6 Refused | Direct scored input; retain source code. |

### Additional source questions required for the original 19-variable contract

These are source-item requirements, not approved new frontend fields. Use verbatim prompts from the authorized questionnaire when available; the descriptions below identify item meaning and routing, not replacement wording.

| Derived model variable(s) | Source item(s) and response contract | Routing and construction gate |
|---|---|---|
| `account`, `account_mob` | FIN1 (formal account); FIN12 (mobile-money use); marginal account/payment signals including FIN34B, FIN39B, FIN43B; retain each source response as 1 Yes, 2 No, 3 Don't know, 4 Refused. | Capture `i24`/`m24` eligibility and all documented branches. These flags and FIN1/FIN12 are absent from the labelled CSV; do not infer them. |
| `anydigpayment` | Source components FIN3, FIN12, FIN25E, FIN26/27, FIN28/29, FIN30/31, FIN32/34, FIN37/38/39, FIN42/43; preserve each item's original yes/no/DK/refusal codes. | Keep source-specific skips and the Q5 abbreviated-questionnaire branch. `findex_q` and FIN12/internal eligibility are not present in the labelled CSV; macro construction must be authorized. |
| `pay_utilities` | FIN30: utility-payment occurrence; FIN31A-D: payment channel(s), each with source codes 1 Yes, 2 No, 3 Don't know, 4 Refused. | FIN31 follows FIN30=1; FIN31C/D have additional chained routes. Keep eligibility flags and then apply the recovered category priority. |
| `receive_wages` | FIN32: wage receipt; FIN34A-D: wage payment methods; each raw question preserves 1 Yes, 2 No, 3 Don't know, 4 Refused. | FIN34 follows FIN32=1 and includes nested routes. Raw answers may be research-only until the `ts_wg_*` definitions are supplied. |
| `receive_transfers` | FIN37/FIN38: government support/pension receipt; FIN39A-D: payment methods; preserve 1 Yes, 2 No, 3 Don't know, 4 Refused for every raw item. | FIN39 follows a Yes to FIN37 or FIN38 and includes nested routes. Raw answers may be research-only until the `ts_gt_*` definitions are supplied. |
| `domestic_remittances` | FH1/FIN28: sent remittance and send channel; FH2/FIN29: received remittance and receive channel; retain separate source responses and 1/2/3/4 Yes/No/DK/Refused meanings. | Keep send/receive filters and questionnaire-version handling; do not combine them by an unapproved direct category. |
| `saved` | FIN17A/B/C/F and FIN18: formal, mobile, informal, old-age, and other saving items; preserve 1 Yes, 2 No, 3 Don't know, 4 Refused at the raw-item boundary. | Respect the FIN17B filter, FIN18 conditional route, and documented survey coverage before applying the verified aggregation. |

| Current field/item | Recommendation | Source question and route |
|---|---|---|
| CON1 | Keep as contextual only; exclude from Scenario A score. | CON1, total sample. |
| CON24 and CON25 | Keep; derive `internet_use`, do not ask the final model variable directly. | CON24 total sample; CON25 after CON24=2/3/4. Preserve the approved formula and states. |
| CON9, CON12 | Keep. | Ask only if CON1=1; preserve source domains. |
| FIN2 | Keep. | Direct response; yes/no/DK/refusal remain distinct. |
| CON18, CON21, CON23 | Keep. | Ask if CON1=1; use exact source wording. |
| CON19 | Keep. | Ask only if CON18=1; never request a PIN/password. |
| FIN24 and FIN24A | Keep both; FIN24 is a routing parent, not a model input. | FIN24A only after FIN24=1..6. Preserve DK/refusal separately. |
| FIN24B | Keep. | Direct item; retain exact duration codes. |
| Current `receive_wages` final-category field | Do not use for scoring; eventually replace with raw source capture only if needed for research. | FIN32 total sample; FIN34A-D after FIN32=1, with nested routes. Final mapping waits for the official `ts_wg_*` definitions. |
| Current `receive_transfers` final-category field | Do not use for scoring; eventually replace with raw source capture only if needed for research. | FIN37/FIN38 total sample; FIN39A-D if either receipt item is yes, with nested routes. Final mapping waits for official `ts_gt_*` definitions. |
| Account model inputs (`account`, `account_mob`) | Add no direct ownership-to-model mapping. Add source items only after full recipe/route approval. | Account construction requires financial/mobile eligibility, account ownership and marginal payment signals; mobile-account construction includes FIN12 and mobile receipt signals such as FIN34B/FIN39B/FIN43B. |
| `anydigpayment` | Add no single broad yes/no substitute. | Preserve the specified payment components and questionnaire-version branch, including the Q5 route. |
| `pay_utilities` | Add FIN30 and routed FIN31A-D source questions; derive only with the approved formula and eligibility states. | FIN31 follows FIN30=1; FIN31C/D have additional routes. |
| `domestic_remittances` | Add distinct send and receive source items; derive only with approved version and route logic. | FH1/FIN28 and FH2/FIN29, with source filters and questionnaire-version handling. |
| `saved` | Add the source saving items if pursuing original-model reproduction; do not score a lone aggregate answer yet. | FIN17A/B/C/F and FIN18 with their filters and survey coverage rules. |

**Question wording gate:** use verbatim wording and response codes from the approved source questionnaire/codebook. Where the existing codebook/report supplies only a field name or short label, do not author substitute wording; obtain the authoritative questionnaire text before implementation. Current non-scoring wage/transfer labels are not that source wording.

## Current form disposition

Keep the verified direct questionnaire items and internet routing above. Keep the progress/navigation/single-page workflow unchanged. Remove/replace the two user-supplied wage/transfer final-category questions only in a later implementation after the macro decision; do not replace them now. The unresolved constructed fields remain blocked and are not customer-visible new fields at this stage.

## Blockers and evidence required

1. Authoritative definitions for `ts_wg_dig`, `ts_wg_cashonly`, `ts_wg_any`, `ts_gt_dig`, `ts_gt_cashonly`, and `ts_gt_any`, including precedence, universe, missing rules, and routes.
2. Complete source recipe and eligibility flags for account/account_mob, digital-payment and other constructed variables, and source/version handling.
3. Exact questionnaire text and tested skip logic for the bank assessment, with all response states retained.
4. Individual-level source-to-output validation and a documented bank-form measurement bridge before claiming equivalence or field readiness.

No imputation, model retraining, scoring change, frontend change, or fabricated customer result was made.
"""
    (REPORT_DIR / "582_wage_transfer_assessment_decision.md").write_text(wages, encoding="utf-8")
    (REPORT_DIR / "583_input_contract_design_comparison.md").write_text(designs, encoding="utf-8")
    (REPORT_DIR / "585_research_model_compatibility_assessment.md").write_text(compatibility, encoding="utf-8")
    (REPORT_DIR / "586_final_component02_input_contract_recommendation.md").write_text(recommendation, encoding="utf-8")


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Labelled Global Findex CSV not found: {SOURCE}")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(SOURCE, low_memory=False)
    missing_model_columns = sorted(set(DOMAINS) - set(frame.columns))
    if missing_model_columns:
        raise ValueError(f"Labelled CSV is missing model variables: {missing_model_columns}")

    distributions = _distribution_rows(frame)
    distributions.extend(_route_rows(frame))
    for field in SOURCE_FIELD_CHECKS:
        present = field in frame.columns
        distributions.append(
            {
                "record_type": "source_field_availability",
                "variable": field,
                "value": "PRESENT" if present else "ABSENT",
                "value_label": "Column availability in labelled CSV",
                "count": len(frame) if present else 0,
                "percent_of_all_rows": 100.0 if present else 0.0,
                "percent_of_nonmissing": None,
                "notes": "Presence does not imply that the field alone reconstructs its final variable.",
            }
        )
    _write_csv(REPORT_DIR / "584_variable_distribution_and_missingness.csv", distributions)

    matrix = [{key: record[key] for key in [
        "variable", "dimension", "definition", "input_type", "source_items",
        "formula_status", "verified_formula", "unverified_formula", "routing",
        "missing_inputs", "direct_question", "semantic_status", "scenario_a_status",
    ]} for record in VARIABLES]
    _write_csv(REPORT_DIR / "580_final_19_variable_dependency_matrix.csv", matrix)

    feasibility = []
    for record in VARIABLES:
        status, decision = FEASIBILITY[record["variable"]]
        feasibility.append(
            {
                "variable": record["variable"],
                "final_definition": record["definition"],
                "candidate_assessment_question": record["direct_question"],
                "source_question_ids": record["source_items"],
                "required_routing": record["routing"],
                "response_categories": "; ".join(
                    f"{code}={label}" for code, label in DOMAINS[record["variable"]].items()
                ),
                "direct_collection_status": status,
                "semantic_equivalence": record["semantic_status"],
                "original_scenario_a_reproduction": record["scenario_a_status"],
                "assessment_decision": decision,
            }
        )
    _write_csv(REPORT_DIR / "581_direct_assessment_feasibility.csv", feasibility)

    variable_summary = []
    for variable in DOMAINS:
        series = frame[variable]
        observed_codes = sorted(
            {int(value) for value in series.dropna().unique() if float(value).is_integer()}
        )
        expected = set(DOMAINS[variable])
        variable_summary.append(
            {
                "variable": variable,
                "rows": int(len(frame)),
                "observed": int(series.notna().sum()),
                "missing": int(series.isna().sum()),
                "missing_percent": round(float(series.isna().mean()) * 100, 4),
                "observed_codes": "|".join(map(str, observed_codes)),
                "codebook_domain": "|".join(map(str, sorted(expected))),
                "unexpected_codes": "|".join(map(str, sorted(set(observed_codes) - expected))),
            }
        )

    source_fields_present = [name for name in SOURCE_FIELD_CHECKS if name in frame.columns]
    source_fields_absent = [name for name in SOURCE_FIELD_CHECKS if name not in frame.columns]
    route_metrics = {
        "con24_yes_rows": int(frame["con24"].eq(1).sum()),
        "con24_followup_route_rows": int(frame["con24"].isin([2, 3, 4]).sum()),
        "con25_values_on_followup_route": int((frame["con24"].isin([2, 3, 4]) & frame["con25"].notna()).sum()),
        "con25_values_outside_followup_route": int((frame["con24"].eq(1) & frame["con25"].notna()).sum()),
        "phone_yes_rows": int(frame["con1"].eq(1).sum()),
        "phone_non_yes_rows": int(frame["con1"].ne(1).sum()),
        "fin24a_eligible_rows": int(frame["fin24"].isin([1, 2, 3, 4, 5, 6]).sum()),
        "fin24a_observed_on_eligible_route": int((frame["fin24"].isin([1, 2, 3, 4, 5, 6]) & frame["fin24a"].notna()).sum()),
        "fin34_outer_route_rows": int(frame["fin32"].eq(1).sum()),
        "fin39_outer_route_rows": int((frame["fin37"].eq(1) | frame["fin38"].eq(1)).sum()),
    }
    summary = {
        "stage": "2O-AG",
        "decision": "DESIGN_A_CANONICAL_RESEARCH_CONTRACT_NOT_FIELD_READY",
        "recommended_design": "A — Original 19-variable contract",
        "field_ready": False,
        "scenario_a_changed": False,
        "kmeans_changed_or_retrained": False,
        "imputation_performed": False,
        "labelled_csv": str(SOURCE),
        "labelled_csv_sha256": _sha256(SOURCE),
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "model_variable_count": len(DOMAINS),
        "all_model_variables_present": not missing_model_columns,
        "variable_missingness": variable_summary,
        "routing_evidence": route_metrics,
        "source_question_fields_present": source_fields_present,
        "source_question_fields_absent": source_fields_absent,
        "wage_transfer_formula_status": "BLOCKED; direct final-category equivalence not established",
        "existing_scenario_a_minimum_valid_items_per_dimension": 2,
        "existing_kmeans_dimensions": [
            "connectivity__score",
            "financial_access__score",
            "digital_financial_usage__score",
            "digital_safety__score",
            "financial_resilience__score",
        ],
        "available_direct_scored_subset": {
            "connectivity": ["internet_use (verified from CON24/25)", "con9", "con12"],
            "financial_access": ["fin2"],
            "digital_financial_usage": [],
            "digital_safety": ["con18", "con19", "con21", "con23"],
            "financial_resilience": ["fin24a", "fin24b"],
        },
        "source_recovery_baseline": "Stage 2O-Y/Z reports; no repeated source search in this stage.",
    }
    (REPORT_DIR / "587_stage2oag_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_markdown_reports(summary)
    print(json.dumps({"report_dir": str(REPORT_DIR), "files": sorted(path.name for path in REPORT_DIR.iterdir())}, indent=2))


if __name__ == "__main__":
    main()
