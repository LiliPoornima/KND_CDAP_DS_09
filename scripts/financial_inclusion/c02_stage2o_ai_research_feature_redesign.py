"""Generate an evidence-only reduced feature proposal for Component 02.

This script writes research reports only. It does not alter the production
scorer, assessment form, model artifacts, or validated research outputs.
"""

from __future__ import annotations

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
    FEATURE_ORDER,
    INPUT_VARIABLES,
    MIN_VALID_ITEMS_BY_DIMENSION,
    SCORE_DIMENSIONS,
    TRANSACTION_MAPS,
)

RAW = ROOT / "data" / "financial_inclusion" / "raw" / "findex_microdata_2025_labelled_update112425.csv"
OUT = ROOT / "outputs" / "financial_inclusion" / "reports" / "58_research_feature_redesign"
QUESTIONNAIRE = "data/financial_inclusion/reference/world_bank_source_materials/findex_2025_questionnaire.pdf"
CONNECTIVITY_QUESTIONNAIRE = "data/financial_inclusion/reference/world_bank_source_materials/findex_2025_connectivity_questionnaire.pdf"
NAMING_SCRIPT = "data/financial_inclusion/reference/world_bank_source_materials/global_findex_microdata_variable_naming_script.R"
AD_SCRIPT = "data/financial_inclusion/reference/world_bank_source_materials/extracted_public_code/AD_2024.R"
FQ_SCRIPT = "data/financial_inclusion/reference/world_bank_source_materials/extracted_public_code/Findex_Questionnaire.R"
TS_SCRIPT = "data/financial_inclusion/reference/world_bank_source_materials/extracted_public_code/Time_Series_Variables.R"
CONSTRUCTED_SCRIPT = "data/financial_inclusion/reference/world_bank_source_materials/extracted_public_code/Constructed_Variables.R"
SOURCE_REPORT = "outputs/financial_inclusion/reports/41_authoritative_source_recovery"
PREVIOUS_DESIGN = "outputs/financial_inclusion/reports/54_component02_final_input_contract_decision"

NAMES = {
    "connectivity__score": "Digital Connectivity",
    "financial_access__score": "Financial Access",
    "digital_financial_usage__score": "Digital Financial Usage",
    "digital_safety__score": "Digital Safety",
    "financial_resilience__score": "Financial Resilience",
}

PROPOSED_DIMENSIONS = {
    "connectivity__score": ["con1", "internet_use", "con9", "con12"],
    "financial_access__score": ["fin1", "fin2"],
    "digital_financial_usage__score": ["fin25e2", "fin26a", "fin26b"],
    "digital_safety__score": ["con18", "con19", "con21", "con23"],
    "financial_resilience__score": ["saved", "fin24a", "fin24b"],
}
PROPOSED_MINIMUMS = {feature: 2 for feature in PROPOSED_DIMENSIONS}
PROPOSED_MAPS: dict[str, dict[int, float]] = {
    "con1": {1: 1.0, 2: 0.0},
    "internet_use": {0: 0.0, 1: 1.0},
    "con9": {1: 1.0, 2: 0.0},
    "con12": {1: 1.0, 2: 0.75, 3: 0.5, 4: 0.25, 7: 0.0},
    "fin1": {1: 1.0, 2: 0.0},
    "fin2": {1: 1.0, 2: 0.0},
    "fin25e2": {1: 1.0, 2: 0.0},
    "fin26a": {1: 1.0, 2: 0.0},
    "fin26b": {1: 1.0, 2: 0.0},
    "con18": {1: 1.0, 2: 0.0},
    "con19": {1: 1.0, 2: 0.0},
    "con21": {1: 0.0, 2: 1.0},
    "con23": {1: 0.0, 2: 1.0},
    "saved": {0: 0.0, 1: 1.0},
    "fin24a": {1: 0.0, 2: 0.5, 3: 1.0},
    "fin24b": {1: 0.0, 2: 1 / 3, 3: 2 / 3, 4: 1.0},
}

FEATURE_INFO: dict[str, dict[str, str]] = {
    "con1": {
        "question_ids": "CON1",
        "question": "Do you have a mobile phone that you use to make and receive PERSONAL calls?",
        "source_class": "Direct questionnaire item",
        "response_codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "Total sample; the official connectivity questionnaire routes downstream phone items from ownership.",
        "verification": "VERIFIED_DIRECT_QUESTION",
        "decision": "Include as a scored connectivity input; the original Scenario A treated it as context only.",
        "reason": "Mobile-phone access is a core, directly measured connectivity construct and permits scoring for respondents without a phone when paired with internet_use.",
        "source": CONNECTIVITY_QUESTIONNAIRE,
    },
    "internet_use": {
        "question_ids": "CON24; CON25",
        "question": "CON24: Have you used the Internet in the past seven days, whether on a mobile phone, a computer, or some other device? CON25: Did you use the Internet in the past three months?",
        "source_class": "Constructed from direct questionnaire items",
        "response_codes": "CON24: 1 Yes; 2 No; 3 Don't know; 4 Refused. CON25: 1 Yes; 2 No; 8 Don't know; 9 Refused",
        "routing": "CON24 total sample; ask CON25 when CON24 is 2, 3, or 4.",
        "verification": "VERIFIED_DERIVATION_144090_ROWS_ZERO_MISMATCHES",
        "decision": "Retain; derive only from stored CON24/CON25 source states.",
        "reason": "The source formula is verified: 1 if either observed response is Yes; 0 only when both applicable paths establish No; otherwise unavailable.",
        "source": f"{CONNECTIVITY_QUESTIONNAIRE}; {SOURCE_REPORT}/435_raw_data_formula_reconciliation.csv",
    },
    "con9": {
        "question_ids": "CON9",
        "question": "Is the main mobile phone you use a smartphone or a basic text phone?",
        "source_class": "Direct questionnaire item",
        "response_codes": "1 Smartphone; 2 Basic text phone; 8 Don't know; 9 Refused",
        "routing": "Ask if CON1=1.",
        "verification": "VERIFIED_DIRECT_QUESTION",
        "decision": "Retain.",
        "reason": "Direct phone capability indicator with the original Scenario A mapping.",
        "source": CONNECTIVITY_QUESTIONNAIRE,
    },
    "con12": {
        "question_ids": "CON12",
        "question": "How frequently do you use a mobile phone? Daily, weekly, monthly, or less than once a month?",
        "source_class": "Direct questionnaire item",
        "response_codes": "1 Daily; 2 Weekly; 3 Monthly; 4 Less than once a month; 7 Never; 8 Don't know; 9 Refused",
        "routing": "Ask if CON1=1.",
        "verification": "VERIFIED_DIRECT_QUESTION",
        "decision": "Retain.",
        "reason": "Direct frequency indicator; the original ordered mapping is retained.",
        "source": CONNECTIVITY_QUESTIONNAIRE,
    },
    "fin1": {
        "question_ids": "FIN1 / WP19548_R",
        "question": "An account can be used to keep or save money, to make or receive payments, or to receive wages, government payments, or financial help. Do you currently have an account at a bank, a savings and credit cooperative, a microfinance institution, or similar formal financial institution? Yes or no?",
        "source_class": "Direct questionnaire item",
        "response_codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "Total sample.",
        "verification": "QUESTION_VERIFIED_RAW_RESPONSE_COLUMN_ABSENT",
        "decision": "Proposed as a scored Financial Access item; empirical response distribution and missingness are unresolved.",
        "reason": "Direct formal-account access is the most direct available questionnaire measure. It must not be populated from account_fin/account, whose official constructions include additional signals.",
        "source": f"{QUESTIONNAIRE}; {AD_SCRIPT}",
    },
    "fin2": {
        "question_ids": "FIN2 / WP14888_R",
        "question": "A debit or ATM card is a card connected to an account that allows you to withdraw money or buy things, and the money is taken out of THAT ACCOUNT right away. Do you, personally, have a debit or ATM card? Yes or no? INTERVIEWER: The respondent must CURRENTLY have a debit or ATM card.",
        "source_class": "Direct questionnaire item",
        "response_codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "Total sample.",
        "verification": "VERIFIED_DIRECT_QUESTION_AND_LABELLED_RESPONSES",
        "decision": "Retain as the second Financial Access item.",
        "reason": "Directly measures a distinct, commonly used transaction-access instrument; the raw labelled source has 143,247 substantive responses.",
        "source": f"{QUESTIONNAIRE}; {FQ_SCRIPT}",
    },
    "fin25e2": {
        "question_ids": "FIN25E_2 / WP24005",
        "question": "In the PAST 12 MONTHS, did you use a mobile phone or card to pay for ANY IN-STORE purchase? Yes or no?",
        "source_class": "Direct questionnaire item",
        "response_codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "Question stem filter: WP19548_R=1 or WP14888_R=1 or WP19480_R=1.",
        "verification": "QUESTION_AND_ROUTE_VERIFIED_RAW_ROUTE_RECONCILIATION_INCOMPLETE",
        "decision": "Proposed as a scored Digital Financial Usage item, subject to resolved route validation.",
        "reason": "Directly observes digital/card payment activity in a concrete use case; no constructed-variable proxy is needed.",
        "source": f"{QUESTIONNAIRE}; {FQ_SCRIPT}",
    },
    "fin26a": {
        "question_ids": "FIN26A / WP21369_R",
        "question": "FIN26 stem: In the PAST 12 MONTHS, have you, personally used a mobile phone or computer to...? Item FIN26A: Make a bill payment. INTERVIEWER: This should not include transactions made through phone calls.",
        "source_class": "Direct questionnaire item",
        "response_codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "FIN26 stem filter: WP19548_R=1 or WP14888_R=1 or WP19480_R=1.",
        "verification": "QUESTION_AND_ROUTE_VERIFIED_RAW_ROUTE_RECONCILIATION_INCOMPLETE",
        "decision": "Proposed as a scored Digital Financial Usage item, subject to resolved route validation.",
        "reason": "Direct, substantive digital transaction behavior; more specific than the unavailable anydigpayment composite.",
        "source": f"{QUESTIONNAIRE}; {FQ_SCRIPT}",
    },
    "fin26b": {
        "question_ids": "FIN26B / WP21370_R",
        "question": "FIN26 stem: In the PAST 12 MONTHS, have you, personally used a mobile phone or computer to...? Item FIN26B: Buy something online that was delivered to you. INTERVIEWER: This should not include transactions made through phone calls.",
        "source_class": "Direct questionnaire item",
        "response_codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "FIN26 stem filter: WP19548_R=1 or WP14888_R=1 or WP19480_R=1.",
        "verification": "QUESTION_AND_ROUTE_VERIFIED_RAW_ROUTE_RECONCILIATION_INCOMPLETE",
        "decision": "Proposed as a scored Digital Financial Usage item, subject to resolved route validation.",
        "reason": "Direct digital purchasing behavior; retained alongside in-store payment and bill payment as distinct use cases.",
        "source": f"{QUESTIONNAIRE}; {FQ_SCRIPT}",
    },
    "con18": {
        "question_ids": "CON18",
        "question": "Is there a lock on the mobile phone that you use, such as a PIN, password, or fingerprint?",
        "source_class": "Direct questionnaire item",
        "response_codes": "1 Yes; 2 No; 8 Don't know; 9 Refused",
        "routing": "Ask if WP17624_CON=1 (mobile-phone owner). Never request the credential itself.",
        "verification": "VERIFIED_DIRECT_QUESTION_AND_PHONE_OWNER_ROUTE; RAW_COVERAGE_AND_ECONOMY_AVAILABILITY_UNRESOLVED",
        "decision": "Retain.",
        "reason": "Direct device-safety practice measure.",
        "source": CONNECTIVITY_QUESTIONNAIRE,
    },
    "con19": {
        "question_ids": "CON19",
        "question": "Are you able to change the PIN or password on the mobile phone that you use without help?",
        "source_class": "Direct questionnaire item",
        "response_codes": "1 Yes; 2 No; 8 Don't know; 9 Refused",
        "routing": "Ask if WP17624_CON=1 (mobile-phone owner); this is not routed on CON18 response. Never request the credential itself.",
        "verification": "VERIFIED_DIRECT_QUESTION_AND_PHONE_OWNER_ROUTE; RAW_COVERAGE_AND_ECONOMY_AVAILABILITY_UNRESOLVED",
        "decision": "Retain.",
        "reason": "Direct security agency measure; not applicable when the respondent does not own a mobile phone.",
        "source": CONNECTIVITY_QUESTIONNAIRE,
    },
    "con21": {
        "question_ids": "CON21",
        "question": "In the PAST 12 MONTHS, did you receive a phone call or SMS or text message on your mobile phone from someone you didn't know asking you to send money?",
        "source_class": "Direct questionnaire item",
        "response_codes": "1 Yes; 2 No; 8 Don't know; 9 Refused",
        "routing": "Ask if WP17624_CON=1 (mobile-phone owner).",
        "verification": "VERIFIED_DIRECT_QUESTION_AND_PHONE_OWNER_ROUTE; RAW_COVERAGE_AND_ECONOMY_AVAILABILITY_UNRESOLVED",
        "decision": "Retain with reverse scoring.",
        "reason": "A reported scam approach is an exposure/risk, not an inclusion strength.",
        "source": CONNECTIVITY_QUESTIONNAIRE,
    },
    "con23": {
        "question_ids": "CON23",
        "question": "In the PAST 12 MONTHS, have you received unwanted and offensive messages, photos or videos to your mobile phone?",
        "source_class": "Direct questionnaire item",
        "response_codes": "1 Yes; 2 No; 8 Don't know; 9 Refused",
        "routing": "Total sample.",
        "verification": "QUESTION_AND_TOTAL_SAMPLE_ROUTE_VERIFIED; RAW_COVERAGE_AND_ECONOMY_AVAILABILITY_UNRESOLVED",
        "decision": "Retain with reverse scoring.",
        "reason": "A reported safety exposure is reverse coded; do not request message content.",
        "source": CONNECTIVITY_QUESTIONNAIRE,
    },
    "saved": {
        "question_ids": "FIN17A; FIN17B; FIN17C; FIN17F; FIN18",
        "question": "FIN17: In the past 12 months, have you saved or set aside any money by: (A) using an account at a bank or similar financial institution (including another person's account); (B) using a mobile money account; (C) using an informal savings group/club or a person outside the family; (F) saving for old age. FIN18: In the past 12 months, have you saved or set aside any money for any reason?",
        "source_class": "Constructed from verified direct questionnaire items",
        "response_codes": "Each item: 1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "FIN17A and FIN17C total sample; FIN17B if WP19480_R=1; no distinct FIN17F filter is printed in the available questionnaire extract; FIN18 if WP15165_R, WP21375_R, WP19486_R, and WP21374_R are all not 1. Confirm FIN17F route and apply only within verified source coverage.",
        "verification": "OFFICIAL_FORMULA_AND_102954_ROW_RECONCILIATION_ZERO_MISMATCHES",
        "decision": "Retain only as a backend-derived feature from source-item responses and explicit route states.",
        "reason": "The official 2024 construction is reproducible: any positive source item -> 1; 0 only for covered respondents with no positive source item; otherwise unavailable.",
        "source": f"{QUESTIONNAIRE}; {TS_SCRIPT}; {SOURCE_REPORT}/435_raw_data_formula_reconciliation.csv",
    },
    "fin24a": {
        "question_ids": "FIN24 (eligibility); FIN24A / WP21377_R",
        "question": "How difficult would it be for you to come up with 150,000 shillings within the NEXT 30 days? Would it be very difficult, somewhat difficult, or not difficult at all?",
        "source_class": "Direct questionnaire item",
        "response_codes": "1 Very difficult; 2 Somewhat difficult; 3 Not difficult at all; 4 Don't know; 5 Refused",
        "routing": "Ask only if FIN24 indicates a possible source (codes 1-6).",
        "verification": "VERIFIED_DIRECT_QUESTION_AND_ROUTE",
        "decision": "Retain; higher mapped value means less difficulty.",
        "reason": "Direct resilience response with documented parent eligibility.",
        "source": QUESTIONNAIRE,
    },
    "fin24b": {
        "question_ids": "FIN24B / WP23999",
        "question": "Suppose your household lost its main source of income. About how long could you cover expenses by using savings, borrowing, selling something you own, seeking help from family and friends, or through some other way? INTERVIEWER: If respondent says a time not included in the scale, for example, 'between one and two months,' select the shorter time frame of 'about one month.'",
        "source_class": "Direct questionnaire item",
        "response_codes": "1 Less than two weeks; 2 About one month; 3 About two months; 4 More than two months; 5 Don't know; 6 Refused",
        "routing": "Total sample.",
        "verification": "VERIFIED_DIRECT_QUESTION; ORIGINAL_SCORING_DIRECTION_REVERSED",
        "decision": "Retain with a corrected monotonic mapping.",
        "reason": "Longer expense coverage represents greater resilience; reverse the original pipeline's descending mapping.",
        "source": f"{QUESTIONNAIRE}; {ROOT / 'scripts/financial_inclusion/c02_stage2o_ah_reduced_feature_model_redesign.py'}",
    },
}

ROUTER_QUESTIONS = [
    {
        "variable": "fin12_13",
        "question_ids": "FIN12_13 / WP19480_R_F",
        "question": "In the past 12 months, have you used a mobile phone to keep or save money, make payments, buy things, or to send or receive money and personally used any mobile money products? This should not include transactions made through phone calls.",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "Total sample; used only as a route signal for FIN25E/FIN26 and FIN17B, not scored as a feature.",
        "source_status": "VERIFIED_QUESTION_RAW_RESPONSE_COLUMN_ABSENT",
        "purpose": "Questionnaire filter requires WP19548_R=1 OR WP14888_R=1 OR WP19480_R=1 for FIN25E/FIN26; FIN17B has the mobile-money route.",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin24",
        "question_ids": "FIN24 / WP21376_R",
        "question": "Now, imagine that you have an emergency and you need to pay 150,000 shillings. What would be the MAIN source of money that you would use to come up with 150,000 shillings within the NEXT 30 days? Please choose only ONE response from the following. Interviewer: If respondent says, 'credit card,' please code as 'A loan from a financial institution, an employer, or a private lender.'",
        "codes": "1 Savings; 2 Family, relatives, or friends; 3 Money from working; 4 A loan from a financial institution, an employer, or a private lender; 5 Selling something you own such as jewelry or livestock; 6 Some other source; 7 I could not come up with the money; 8 Don't know; 9 Refused",
        "routing": "Total sample; FIN24A is asked only when WP21376_R=1, 2, 3, 4, 5, or 6.",
        "source_status": "VERIFIED_QUESTION_AND_ROUTE",
        "purpose": "Determine whether FIN24A is asked; non-applicability is not scored as No.",
        "source": QUESTIONNAIRE,
    },
]

SOURCE_QUESTION_COMPONENTS = [
    {
        "variable": "con24",
        "question_ids": "CON24",
        "question": "Have you used the Internet in the past seven days, whether on a mobile phone, a computer, or some other device?",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "Total sample; if response is 2, 3, or 4, ask CON25.",
        "role": "Source item for internet_use",
        "source": CONNECTIVITY_QUESTIONNAIRE,
    },
    {
        "variable": "con25",
        "question_ids": "CON25",
        "question": "Did you use the Internet in the PAST THREE MONTHS?",
        "codes": "1 Yes; 2 No; 8 Don't know; 9 Refused",
        "routing": "Ask if CON24 is 2, 3, or 4.",
        "role": "Conditional source item for internet_use",
        "source": CONNECTIVITY_QUESTIONNAIRE,
    },
    {
        "variable": "fin17a",
        "question_ids": "FIN17A / WP15165_R",
        "question": "FIN17 stem: In the PAST 12 MONTHS, have you saved or set aside any money by __________? Item: Using an account at a bank or similar financial institution (INTERVIEWER: This can include using another person's account).",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "FIN17A total sample.",
        "role": "Source item for saved",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin17b",
        "question_ids": "FIN17B / WP21375_R",
        "question": "FIN17 stem: In the PAST 12 MONTHS, have you saved or set aside any money by __________? Item: Using a mobile money account.",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "FILTER WP19480_R=1.",
        "role": "Source item for saved",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin17c",
        "question_ids": "FIN17C / WP19486_R",
        "question": "FIN17 stem: In the PAST 12 MONTHS, have you saved or set aside any money by __________? Item: Using an informal savings group/club such as a merry-go-round or a burial society, VICOBA or a person outside the family.",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "FIN17C total sample.",
        "role": "Source item for saved",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin17f",
        "question_ids": "FIN17F / WP21374_R",
        "question": "In the PAST 12 MONTHS, have you saved or set aside any money for your OLD AGE?",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "The available questionnaire extract prints no separate FIN17F filter; confirm its universe before field routing.",
        "role": "Source item for saved",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin18",
        "question_ids": "FIN18 / WP14914_R",
        "question": "In the PAST 12 MONTHS, have you saved or set aside any money for any reason?",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "Ask when FIN17A/B/C/F are not Yes, following source applicability/coverage rules.",
        "role": "Source item for saved",
        "source": QUESTIONNAIRE,
    },
]

FIELD_COLLECTION = {
    "internet_use": "Collect CON24; if CON24 is 2, 3, or 4, collect CON25; derive internet_use from both source states.",
    "saved": "Collect FIN17A/B/C/F and routed FIN18 separately; capture not-asked/applicability and survey-coverage states; derive saved. Confirm FIN17F route before deployment.",
    "fin25e2": "Ask the direct FIN25E_2 item only after the official FIN1=Yes OR FIN2=Yes OR FIN12_13=Yes filter.",
    "fin26a": "Ask the FIN26 stem and FIN26A item only after the official FIN1=Yes OR FIN2=Yes OR FIN12_13=Yes filter.",
    "fin26b": "Ask the FIN26 stem and FIN26B item only after the official FIN1=Yes OR FIN2=Yes OR FIN12_13=Yes filter.",
}

ORIGINAL_REASON = {
    "con1": "Context/routing only in original Scenario A; proposed as a direct scored connectivity measure.",
    "account": "Constructed union with eligibility and marginal payment signals; not equivalent to direct FIN1.",
    "account_mob": "Constructed account-ownership output requiring mobile money eligibility and several marginal payment signals.",
    "anydigpayment": "Broad constructed composite with a questionnaire-version branch and inputs unavailable in the bank-facing contract.",
    "pay_utilities": "Constructed payment-method category; exact direct reconstruction requires FIN30/FIN31, eligibility, and nested routes.",
    "receive_wages": "Unresolved ts_wg_* source macros; excluded.",
    "receive_transfers": "Unresolved ts_gt_* source macros; excluded.",
    "domestic_remittances": "Constructed send/receive aggregate with version and filter dependencies; excluded.",
    "saved": "Keep only when derived from the documented source questions and coverage state.",
    "fin24b": "Retain direct item but correct reversed original mapping.",
}

ALTERNATIVE_DECISIONS = [
    {
        "variable": "fin10",
        "dimension": "Financial Access (candidate)",
        "question_ids": "FIN10 / WP14891_R",
        "question": "A credit card is a card that allows you to borrow money in order to make payments or buy things, and you can pay the balance off later. Do you, personally, have a credit card?",
        "response_mapping": "1 Yes -> 1; 2 No -> 0; 3 Don't know and 4 Refused -> missing",
        "routing": "Official questionnaire filter: WP19548_R=1 or WP14888_R=1.",
        "valid_n": None,
        "missing_percent": None,
        "verification": "Direct questionnaire wording verified; raw variable coverage is restricted and overlaps debit-card access.",
        "decision": "Exclude from minimum design: conditional credit-card ownership duplicates card access and reduces coverage; consider only as a separately validated optional item.",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin3",
        "dimension": "Digital Financial Usage (candidate)",
        "question_ids": "FIN3 / WP23973",
        "question": "Thinking ONLY about your account at a bank or similar financial institution, in the PAST 12 MONTHS, did you use a card or a MOBILE PHONE to make payments, buy things, or to send or receive money using your account? Yes or no? INTERVIEWER: This should not include transactions made through phone calls.",
        "response_mapping": "1 Yes -> 1; 2 No -> 0; 3 Don't know and 4 Refused -> missing",
        "routing": "WP19548_R=1 or WP14888_R=1; excludes mobile-money-only users.",
        "valid_n": None,
        "missing_percent": None,
        "verification": "Question and codebook route verified; narrower FI-account universe and labelled `fin3` semantics/output construction require additional reconciliation.",
        "decision": "Exclude from minimum design in favor of FIN25E_2/FIN26A/B, which include mobile money in their source filter and distinguish use cases.",
        "source": QUESTIONNAIRE,
    },
]

DIRECT_QUESTION_CANDIDATES = [
    {
        "variable": "con13",
        "dimension": "Digital Connectivity",
        "question_ids": "CON13",
        "question": "Did you use a mobile phone in the PAST 3 MONTHS?",
        "codes": "1 Yes; 2 No; 8 Don't know; 9 Refused",
        "routing": "WP17624_CON=1 and CON12 response WP24035 is 4, 7, 8, or 9.",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Not selected: conditional and overlaps the broader approved internet_use/phone-frequency measures.",
        "source": CONNECTIVITY_QUESTIONNAIRE,
    },
    {
        "variable": "con26",
        "dimension": "Digital Connectivity",
        "question_ids": "CON26",
        "question": "In a typical month, how frequently do you use the Internet? Daily, weekly, monthly, or less than once a month? Interviewer: If the respondent says, 'bi-weekly,' code as 'monthly'; if the respondent says, 'once a year,' code as 'less than once a month.'",
        "codes": "1 Daily; 2 Weekly; 3 Monthly; 4 Less than once a month; 7 Never; 8 Don't know; 9 Refused",
        "routing": "WP15862_CON=1 or WP24047=1 (CON24 or CON25 affirmative).",
        "map": {1: 1.0, 2: 0.75, 3: 0.5, 4: 0.25, 7: 0.0},
        "decision": "Not selected: conditional frequency item overlaps derived internet_use and would add conditional missingness.",
        "source": CONNECTIVITY_QUESTIONNAIRE,
    },
    {
        "variable": "fin10",
        "dimension": "Financial Access",
        "question_ids": "FIN10 / WP14891_R",
        "question": "A credit card is a card that allows you to BORROW money in order to make payments or buy things, and you can pay the balance off later. Do you, personally, have a credit card?",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "WP19548_R=1 or WP14888_R=1.",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Not selected: narrower, conditional credit access overlaps the debit-card item and is missing for 63% of labelled rows.",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin12_13",
        "dimension": "Financial Access / Digital Financial Usage (router)",
        "question_ids": "FIN12_13 / WP19480_R_F",
        "question": "In the PAST 12 MONTHS, have you used a mobile phone to keep or save money, make payments, buy things, or to send or receive money and personally used any mobile money products? INTERVIEWER: This should not include transactions made through phone calls.",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "Total sample; the official FIN25E/FIN26 item filter includes a Yes on this item.",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Collect as a routing field only; it is a broad mobile-money access/use construct, is absent from the labelled CSV, and does not replace FIN1 or the distinct usage questions.",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin3",
        "dimension": "Digital Financial Usage",
        "question_ids": "FIN3 / WP23973",
        "question": "Thinking ONLY about your account at a bank or similar financial institution, in the PAST 12 MONTHS, did you use a card or a MOBILE PHONE to make payments, buy things, or to send or receive money using your account? Yes or no? INTERVIEWER: This should not include transactions made through phone calls.",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "WP19548_R=1 or WP14888_R=1; mobile-money-only respondents are excluded.",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Not selected: FI-account-only universe excludes mobile-money-only use and its source semantics need separate reconciliation.",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin25e1",
        "dimension": "Digital Financial Usage",
        "question_ids": "FIN25E_1 / WP24004",
        "question": "Do you typically use a mobile phone or card to pay for household food or cleaning supplies? Yes or no?",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "WP19548_R=1 or WP14888_R=1 or WP19480_R=1.",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Not selected in minimum set: overlaps broader FIN25E_2 in-store use; could be a substitute only after item availability/measurement validation.",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin25e2",
        "dimension": "Digital Financial Usage",
        "question_ids": "FIN25E_2 / WP24005",
        "question": "In the PAST 12 MONTHS, did you use a mobile phone or card to pay for ANY IN-STORE purchase? Yes or no?",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "WP19548_R=1 or WP14888_R=1 or WP19480_R=1.",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Selected: direct, broad in-store digital/card payment use.",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin26a",
        "dimension": "Digital Financial Usage",
        "question_ids": "FIN26A / WP21369_R",
        "question": "FIN26 stem: In the PAST 12 MONTHS, have you, personally used a mobile phone or computer to...? Item FIN26A: Make a bill payment. INTERVIEWER: This should not include transactions made through phone calls.",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "WP19548_R=1 or WP14888_R=1 or WP19480_R=1.",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Selected: direct bill-payment use.",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin26b",
        "dimension": "Digital Financial Usage",
        "question_ids": "FIN26B / WP21370_R",
        "question": "FIN26 stem: In the PAST 12 MONTHS, have you, personally used a mobile phone or computer to...? Item FIN26B: Buy something online that was delivered to you. INTERVIEWER: This should not include transactions made through phone calls.",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "WP19548_R=1 or WP14888_R=1 or WP19480_R=1.",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Selected: direct online purchase use.",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin27",
        "dimension": "Digital Financial Usage",
        "question_ids": "FIN27 / WP21371_R",
        "question": "Do you usually pay online or in cash when the order is delivered?",
        "codes": "1 Pay online; 2 In cash; 3 Both; 4 Don't know; 5 Refused",
        "routing": "Asked only when FIN26B=Yes.",
        "map": {},
        "decision": "Not selected: nested channel follow-up for FIN26B users; adding it would double-weight the same online purchase and exclude all other respondents.",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin28",
        "dimension": "Digital Financial Usage",
        "question_ids": "FIN28 / WP21379_R",
        "question": "In the PAST 12 MONTHS, have you GIVEN or SENT money to relatives or friends living in a different city inside Tanzania directly from an account or phone? Yes or no?",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "FH1=1 (WP19494_R=1).",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Not selected: direct source question and labelled response column are present, but only after a positive domestic-remittance sending screen; it cannot be treated as a broad-population digital-use measure.",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin29",
        "dimension": "Digital Financial Usage",
        "question_ids": "FIN29 / WP21381_R",
        "question": "In the PAST 12 MONTHS, have you, personally, RECEIVED MONEY from relatives or friends living in a different city inside Tanzania directly into an account or phone? Yes or no?",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "FH2=1 (WP24018=1).",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Not selected: direct source question and labelled response column are present, but only after a positive domestic-remittance receipt screen; it cannot be treated as a broad-population digital-use measure.",
        "source": QUESTIONNAIRE,
    },
    {
        "variable": "fin31a",
        "dimension": "Digital Financial Usage",
        "question_ids": "FIN31A / WP19504_R",
        "question": "FIN31 stem: In the PAST 12 MONTHS, have you, personally, made payments for electricity, water, OR trash collection in any of the following ways? Item FIN31A: You used an account at a bank or similar financial institution.",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "WP14940=1 (affirmative FIN30); FIN31 response items use 1 Yes, 2 No, 3 DK, 4 Refused.",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Not selected: narrowly conditional utility-payment method; source skip states/eligibility must be distinguished from a No.",
        "source": f"{QUESTIONNAIRE}; {FQ_SCRIPT}",
    },
    {
        "variable": "fin31b",
        "dimension": "Digital Financial Usage",
        "question_ids": "FIN31B / WP19505",
        "question": "FIN31 stem: In the PAST 12 MONTHS, have you, personally, made payments for electricity, water, OR trash collection in any of the following ways? Item FIN31B: You used a mobile phone to make a payment.",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "WP14940=1 (affirmative FIN30); FIN31 response items use 1 Yes, 2 No, 3 DK, 4 Refused.",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Not selected: narrowly conditional utility-payment method; source skip states/eligibility must be distinguished from a No.",
        "source": f"{QUESTIONNAIRE}; {FQ_SCRIPT}",
    },
    {
        "variable": "fin34b",
        "dimension": "Digital Financial Usage",
        "question_ids": "FIN34B / WP19509_R",
        "question": "FIN34 stem: In the PAST 12 MONTHS, has an EMPLOYER paid your salary or wages in any of the following ways? Item FIN34B: You received payments through a mobile phone.",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "WP19507_R=1 (affirmative FIN32); FIN34 response items use 1 Yes, 2 No, 3 DK, 4 Refused.",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Not selected: limited to wage recipients, and the official receive_wages macro contract remains unresolved.",
        "source": f"{QUESTIONNAIRE}; {FQ_SCRIPT}",
    },
    {
        "variable": "fin39b",
        "dimension": "Digital Financial Usage",
        "question_ids": "FIN39B / WP19517_R",
        "question": "FIN39 stem: In the PAST 12 MONTHS, have you received this money from the government in any of the following ways? Item FIN39B: You received payments through a mobile phone.",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "WP21386=1 or WP19515=1 (affirmative FIN37 or FIN38); FIN39 response items use 1 Yes, 2 No, 3 DK, 4 Refused.",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Not selected: limited to benefit/pension recipients and does not replace the unresolved transfer composite.",
        "source": f"{QUESTIONNAIRE}; {FQ_SCRIPT}",
    },
    {
        "variable": "fin43b",
        "dimension": "Digital Financial Usage",
        "question_ids": "FIN43B / WP19524",
        "question": "FIN43 stem: In the PAST 12 MONTHS, have you received money for the sale of agricultural products, crops, produce, or livestock in any of the following ways? Item FIN43B: You received payments through a mobile phone.",
        "codes": "1 Yes; 2 No; 3 Don't know; 4 Refused",
        "routing": "WP19522=1 (affirmative FIN42); FIN43 response items use 1 Yes, 2 No, 3 DK, 4 Refused.",
        "map": {1: 1.0, 2: 0.0},
        "decision": "Not selected: narrow agricultural-payment universe and not fielded/applicable to every customer.",
        "source": f"{QUESTIONNAIRE}; {FQ_SCRIPT}",
    },
    {
        "variable": "con22",
        "dimension": "Digital Safety",
        "question_ids": "CON22",
        "question": "Did you send the money to this person? INTERVIEWER: If the respondent says they have had more than one call or text, READ: 'Please think about the most recent call or text you received from someone you didn't know who asked you to send money.'",
        "codes": "1 Yes; 2 No; 8 Don't know; 9 Refused",
        "routing": "WP24044=1 (CON21=Yes); do not use as a safety score because this is the scam response behavior.",
        "map": {},
        "decision": "Not selected: highly conditional and does not establish whether the respondent suffered a loss; avoid turning this safety event into a customer-blaming score.",
        "source": CONNECTIVITY_QUESTIONNAIRE,
    },
]


def _as_numeric(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[name], errors="coerce")


def _mapping_for_original(variable: str) -> dict[int, float]:
    return BASE_MAPS.get(variable, TRANSACTION_MAPS.get(variable, {}))


def _map_series(series: pd.Series, mapping: dict[int, float]) -> pd.Series:
    return series.map(mapping).astype(float)


def _item_metrics(frame: pd.DataFrame, variable: str, mapping: dict[int, float]) -> dict[str, Any]:
    values = _as_numeric(frame, variable)
    mapped = _map_series(values, mapping)
    domain_observed = int(values.notna().sum())
    valid = int(mapped.notna().sum())
    non_substantive = domain_observed - valid
    total = len(frame)
    return {
        "variable": variable,
        "raw_column_present": variable in frame.columns,
        "respondent_n": total,
        "valid_scoring_response_n": valid if variable in frame.columns else None,
        "non_substantive_code_n": non_substantive if variable in frame.columns else None,
        "system_missing_n": total - domain_observed if variable in frame.columns else None,
        "scoring_unavailable_percent_of_all_rows": round(100 * (total - valid) / total, 4) if variable in frame.columns else None,
        "raw_observed_percent": round(100 * domain_observed / total, 4) if variable in frame.columns else None,
        "raw_code_counts_json": json.dumps(
            {str(key): int(value) for key, value in values.value_counts(dropna=False).sort_index(key=lambda x: x.astype(str)).items()},
            sort_keys=True,
        ) if variable in frame.columns else None,
    }


def _score_coverage(frame: pd.DataFrame, dimensions: dict[str, list[str]], maps: dict[str, dict[int, float]]) -> list[dict[str, Any]]:
    mapped = pd.DataFrame(
        {variable: _map_series(_as_numeric(frame, variable), maps[variable]) for features in dimensions.values() for variable in features},
        index=frame.index,
    )
    result = []
    for feature, variables in dimensions.items():
        available = [variable for variable in variables if variable in frame.columns]
        if len(available) != len(variables):
            result.append({
                "dimension_score_column": feature,
                "dimension": NAMES[feature],
                "proposed_indicator_count": len(variables),
                "raw_columns_available": len(available),
                "minimum_valid_items": 2,
                "respondents_with_minimum_items": None,
                "respondents_with_score": None,
                "coverage_percent": None,
                "status": "NOT_MEASURABLE_FROM_LABELLED_MICRODATA",
                "reason": f"Required source response column(s) absent: {', '.join(sorted(set(variables) - set(available)))}.",
            })
            continue
        counts = mapped[variables].notna().sum(axis=1)
        scored = counts >= 2
        result.append({
            "dimension_score_column": feature,
            "dimension": NAMES[feature],
            "proposed_indicator_count": len(variables),
            "raw_columns_available": len(available),
            "minimum_valid_items": 2,
            "respondents_with_minimum_items": int(scored.sum()),
            "respondents_with_score": int(scored.sum()),
            "coverage_percent": round(100 * scored.mean(), 4),
            "status": "OBSERVED_CANDIDATE_COVERAGE",
            "reason": "Counts are based on raw nonmissing values mapped by the proposed item rules; questionnaire route validity is assessed separately.",
        })
    return result


def _write_csv(name: str, rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig")
    return frame


def main() -> None:
    if not RAW.exists():
        raise FileNotFoundError(RAW)
    headers = pd.read_csv(RAW, nrows=0).columns.tolist()
    source_fields = set(INPUT_VARIABLES) | {
        "con13", "con22", "con26", "fin1", "fin2", "fin3", "fin10",
        "fin12_13", "fin24", "fin25e1", "fin25e2", "fin26a", "fin26b",
        "fin27", "fin28", "fin29", "fin31a", "fin31b", "fin34b", "fin39b",
        "fin43b", "fin17a", "fin17b", "fin17c", "fin17f", "fin18", "account_fin", "account_mob",
    }
    usecols = sorted(source_fields & set(headers))
    frame = pd.read_csv(RAW, usecols=usecols, low_memory=False)
    total = len(frame)
    OUT.mkdir(parents=True, exist_ok=True)

    feature_rows: list[dict[str, Any]] = []
    for dimension, variables in PROPOSED_DIMENSIONS.items():
        for position, variable in enumerate(variables, start=1):
            info = FEATURE_INFO[variable]
            mapping = PROPOSED_MAPS[variable]
            metric = _item_metrics(frame, variable, mapping)
            feature_rows.append({
                "feature_order": position,
                "variable": variable,
                "dimension_score_column": dimension,
                "dimension": NAMES[dimension],
                "source_question_ids": info["question_ids"],
                "official_source_question": info["question"],
                "source_class": info["source_class"],
                "response_codes": info["response_codes"],
                "response_mapping": json.dumps(mapping, sort_keys=True),
                "reverse_coding": variable in {"con21", "con23"},
                "routing_and_eligibility": info["routing"],
                "valid_scoring_response_n": metric["valid_scoring_response_n"],
                "non_substantive_code_n": metric["non_substantive_code_n"],
                "system_missing_n": metric["system_missing_n"],
                "scoring_unavailable_percent_of_all_rows": metric["scoring_unavailable_percent_of_all_rows"],
                "raw_column_present": metric["raw_column_present"],
                "verification_status": info["verification"],
                "officer_form_collection": FIELD_COLLECTION.get(
                    variable,
                    "Ask the listed direct questionnaire item, preserve the original response code, and record route/nonresponse state separately.",
                ),
                "reason_for_inclusion_or_exclusion": info["decision"] + " " + info["reason"],
                "evidence_source": info["source"],
            })
    _write_csv("580_final_proposed_feature_register.csv", feature_rows)

    question_rows: list[dict[str, Any]] = []
    for variable, info in FEATURE_INFO.items():
        uses = [feature for feature, variables in PROPOSED_DIMENSIONS.items() if variable in variables]
        question_rows.append({
            "variable": variable,
            "source_question_ids": info["question_ids"],
            "official_question_wording": info["question"],
            "response_codes": info["response_codes"],
            "respondent_universe_and_skip_logic": info["routing"],
            "role_in_design": "scored feature" if uses else "source derivation",
            "dimension": "; ".join(NAMES[item] for item in uses),
            "verification_status": info["verification"],
            "officer_form_collection": FIELD_COLLECTION.get(
                variable,
                "Collect the listed direct source question/item and preserve its route/nonresponse state.",
            ),
            "source_reference": info["source"],
        })
    question_rows.extend({
        "variable": item["variable"],
        "source_question_ids": item["question_ids"],
        "official_question_wording": item["question"],
        "response_codes": item["codes"],
        "respondent_universe_and_skip_logic": item["routing"],
        "role_in_design": "routing only; never scored",
        "dimension": "",
        "verification_status": item["source_status"],
        "officer_form_collection": "Collect the official source response for routing; preserve DK/refusal and not-asked states; never score as a dimension feature.",
        "source_reference": item["source"],
    } for item in ROUTER_QUESTIONS)
    question_rows.extend({
        "variable": item["variable"],
        "source_question_ids": item["question_ids"],
        "official_question_wording": item["question"],
        "response_codes": item["codes"],
        "respondent_universe_and_skip_logic": item["routing"],
        "role_in_design": item["role"],
        "dimension": "Financial Resilience" if item["variable"].startswith("fin17") or item["variable"] == "fin18" else "Digital Connectivity",
        "verification_status": "OFFICIAL_QUESTIONNAIRE_TEXT; ROUTE_UNRESOLVED" if item["variable"] == "fin17f" else "OFFICIAL_QUESTIONNAIRE_SOURCE_ITEM",
        "officer_form_collection": "Collect source response in the form and capture the stated route state.",
        "source_reference": item["source"],
    } for item in SOURCE_QUESTION_COMPONENTS)
    _write_csv("581_source_question_mapping.csv", question_rows)

    scoring_rows = []
    for dimension, variables in PROPOSED_DIMENSIONS.items():
        for variable in variables:
            scoring_rows.append({
                "dimension_score_column": dimension,
                "dimension": NAMES[dimension],
                "indicator": variable,
                "response_mapping": json.dumps(PROPOSED_MAPS[variable], sort_keys=True),
                "reverse_coded": variable in {"con21", "con23"},
                "aggregate_formula": "Unweighted arithmetic mean of available mapped indicators.",
                "minimum_valid_indicators": 2,
                "missing_non_substantive_policy": "Only substantive mapped source codes count. DK, Refused, Missing, NOT_ASKED, NOT_APPLICABLE, and unverified coverage remain distinct in captured data and contribute no mapped item.",
                "routing_rule": FEATURE_INFO[variable]["routing"],
                "method_note": (
                    "FIN24B map is intentionally ascending with longer expense coverage scoring higher."
                    if variable == "fin24b" else
                    "Derived from the documented source formula; only emit No when source coverage and every applicable route establish no positive item."
                    if variable == "saved" else
                    "Internet use is derived from CON24/CON25, never manually entered."
                    if variable == "internet_use" else
                    "Reverse-coded exposure: Yes is lower safety."
                    if variable in {"con21", "con23"} else
                    "Direct item; retain the original questionnaire response and state."
                ),
            })
    _write_csv("582_dimension_scoring_specification.csv", scoring_rows)

    proposed_coverage = []
    for dimension, variables in PROPOSED_DIMENSIONS.items():
        for variable in variables:
            proposed_coverage.append({
                "design": "proposed_reduced",
                "dimension_score_column": dimension,
                "dimension": NAMES[dimension],
                **_item_metrics(frame, variable, PROPOSED_MAPS[variable]),
                "coverage_interpretation": (
                    "No labelled FIN1 response column; do not infer its coverage from account_fin/account."
                    if variable == "fin1" else
                    "Derived feature is available as a labelled output only; for the form it must be reproduced from source items."
                    if variable == "saved" else
                    "Questionnaire route is verified but raw respondent-level route cannot be reconstructed for all respondents."
                    if variable in {"fin25e2", "fin26a", "fin26b"} else
                    "Raw field-level coverage; CSV missingness does not distinguish NOT_ASKED from unanswered or not applicable."
                ),
            })
    original_feature_to_dimension = {
        variable: feature
        for feature, variables in SCORE_DIMENSIONS.items()
        for variable in variables
    }
    for variable in INPUT_VARIABLES:
        if variable == "con1":
            continue
        dimension = original_feature_to_dimension[variable]
        proposed_coverage.append({
            "design": "original_19_contract",
            "dimension_score_column": dimension,
            "dimension": NAMES[dimension],
            **_item_metrics(frame, variable, _mapping_for_original(variable)),
            "coverage_interpretation": (
                "Original derived/constructed indicator; raw labelled missingness does not establish form-level reproducibility."
            ),
        })
    for item in SOURCE_QUESTION_COMPONENTS:
        dimension = (
            "financial_resilience__score"
            if item["variable"].startswith("fin17") or item["variable"] == "fin18"
            else "connectivity__score"
        )
        proposed_coverage.append({
            "design": "proposed_source_question",
            "dimension_score_column": dimension,
            "dimension": NAMES[dimension],
            **_item_metrics(frame, item["variable"], {1: 1.0, 2: 0.0}),
            "coverage_interpretation": "Direct source item used to derive a documented feature; raw blanks do not distinguish not asked, not applicable, and unanswered.",
        })
    _write_csv("583_coverage_and_missingness.csv", proposed_coverage)

    dimension_coverage = _score_coverage(frame, PROPOSED_DIMENSIONS, PROPOSED_MAPS)
    # FIN1 absence means the true revised Financial Access row count cannot be measured.
    _write_csv("584_proposed_dimension_coverage.csv", dimension_coverage)

    fin26_route_proxy = (
        _as_numeric(frame, "account_fin").eq(1)
        | _as_numeric(frame, "account_mob").eq(1)
    )
    route_rows = []
    for variable in ("fin25e2", "fin26a", "fin26b"):
        response = _as_numeric(frame, variable)
        valid = response.isin([1, 2])
        nonmissing = response.notna()
        route_rows.append({
            "variable": variable,
            "official_questionnaire_filter": "FIN1=1 OR FIN2=1 OR FIN12_13=1",
            "available_data_proxy": "account_fin=1 OR account_mob=1",
            "proxy_eligible_n": int(fin26_route_proxy.sum()),
            "nonmissing_responses_n": int(nonmissing.sum()),
            "substantive_responses_inside_proxy_n": int((valid & fin26_route_proxy).sum()),
            "nonmissing_responses_inside_proxy_n": int((nonmissing & fin26_route_proxy).sum()),
            "substantive_responses_outside_proxy_n": int((valid & ~fin26_route_proxy).sum()),
            "nonmissing_responses_outside_proxy_n": int((nonmissing & ~fin26_route_proxy).sum()),
            "substantive_coverage_inside_proxy_percent": round(100 * (valid & fin26_route_proxy).sum() / fin26_route_proxy.sum(), 4),
            "interpretation": "Proxy comparison only: FIN1 direct responses and FIN12_13 are absent; account_fin/account_mob are not equivalent to the exact questionnaire filter.",
        })
    _write_csv("585_digital_usage_route_reconciliation.csv", route_rows)

    alternative_rows = []
    for record in ALTERNATIVE_DECISIONS:
        variable = record["variable"]
        mapping = {1: 1.0, 2: 0.0}
        metric = _item_metrics(frame, variable, mapping)
        alternative_rows.append({
            **record,
            "valid_n": metric["valid_scoring_response_n"],
            "missing_percent": metric["scoring_unavailable_percent_of_all_rows"],
        })
    _write_csv("586_alternative_direct_indicator_review.csv", alternative_rows)

    candidate_rows = []
    for candidate in DIRECT_QUESTION_CANDIDATES:
        variable = candidate["variable"]
        metric = _item_metrics(frame, variable, candidate["map"])
        candidate_rows.append({
            "variable": variable,
            "dimension_or_role": candidate["dimension"],
            "source_question_ids": candidate["question_ids"],
            "official_question_wording": candidate["question"],
            "response_codes": candidate["codes"],
            "candidate_yes_no_mapping_not_approved": json.dumps(candidate["map"], sort_keys=True),
            "routing_and_eligibility": candidate["routing"],
            "verification_status": "OFFICIAL_QUESTIONNAIRE_TEXT_AND_ROUTE_VERIFIED; respondent-level eligibility is not route-adjusted here",
            "raw_column_present": metric["raw_column_present"],
            "raw_observed_n_not_route_adjusted": (
                int(metric["respondent_n"] - metric["system_missing_n"])
                if metric["raw_column_present"] else None
            ),
            "substantive_yes_no_n_under_candidate_mapping_not_route_adjusted": metric["valid_scoring_response_n"] if candidate["map"] else None,
            "non_substantive_code_n": metric["non_substantive_code_n"] if candidate["map"] else None,
            "system_missing_n": metric["system_missing_n"],
            "raw_column_missing_percent_of_all_rows_not_route_adjusted": (
                round(100 * metric["system_missing_n"] / total, 4)
                if metric["raw_column_present"] else None
            ),
            "raw_code_counts_json": metric["raw_code_counts_json"],
            "decision_and_reason": candidate["decision"],
            "source_reference": candidate["source"],
        })
    _write_csv("589_direct_question_candidate_inventory.csv", candidate_rows)

    comparison_rows = [
        {
            "dimension": NAMES[feature],
            "original_variables": "; ".join(SCORE_DIMENSIONS[feature]),
            "proposed_variables": "; ".join(PROPOSED_DIMENSIONS[feature]),
            "original_indicator_count": len(SCORE_DIMENSIONS[feature]),
            "proposed_indicator_count": len(PROPOSED_DIMENSIONS[feature]),
            "minimum_valid_items": 2,
            "change_type": (
                "New direct formal-account/card questions; FIN1 raw data absent."
                if feature == "financial_access__score" else
                "Replace unverified constructed composites with direct transaction questions; source route discrepancy unresolved."
                if feature == "digital_financial_usage__score" else
                "Add direct phone ownership; retain prior internet and phone capability/frequency inputs."
                if feature == "connectivity__score" else
                "Retain original direct indicators and reverse mappings."
                if feature == "digital_safety__score" else
                "Retain saved and emergency items; correct reversed FIN24B direction."
            ),
            "existing_model_compatible": feature in {"digital_safety__score"},
        }
        for feature in FEATURE_ORDER
    ]
    _write_csv("587_original_vs_reduced_design.csv", comparison_rows)

    blockers = [
        {
            "blocker_id": "B01",
            "scope": "Financial Access / FIN1",
            "evidence": "Official questionnaire defines FIN1 / WP19548_R and its total-sample route, but the 199-column labelled CSV contains no `fin1` or WP19548_R response column.",
            "impact": "Cannot measure direct FIN1 respondent coverage, missingness, distribution, or revised Financial Access scores from the existing cohort. account_fin/account are constructed and are not substitutes.",
            "required_evidence": "Authorized respondent-level FIN1 source responses or an official documented bridge with item-level validation.",
            "status": "UNRESOLVED",
        },
        {
            "blocker_id": "B02",
            "scope": "Digital Financial Usage route",
            "evidence": "Questionnaire requires FIN1=1 OR FIN2=1 OR FIN12_13=1 for FIN25E/FIN26. FIN12_13 is absent from the labelled CSV; Stage 2N proxy finds 3,541 substantive FIN26A and 3,544 substantive FIN26B responses outside account_fin/account_mob union.",
            "impact": "Observed labelled responses cannot verify the official filter or explain outside-filter records; effective eligible coverage and field missingness remain provisional.",
            "required_evidence": "FIN1 and FIN12_13 source response columns, questionnaire-wave/economy route metadata, and authoritative explanation of outside-filter records.",
            "status": "UNRESOLVED",
        },
        {
            "blocker_id": "B03",
            "scope": "Original constructed indicators",
            "evidence": "Stage 2O-Y/Z recovers some official formulas; receive_wages and receive_transfers reference undefined ts_wg_* and ts_gt_* macros. Other composites require absent WP source inputs/flags.",
            "impact": "Original 19-variable design cannot be operationalized faithfully by asking officers for constructed outputs or imputing proxies.",
            "required_evidence": "Authoritative definitions, eligibility/precedence/missing rules, and complete respondent-level source inputs.",
            "status": "UNRESOLVED",
        },
        {
            "blocker_id": "B04",
            "scope": "Model compatibility",
            "evidence": "Financial Access and Digital Financial Usage indicator sets change; CON1 enters connectivity score; FIN24B is corrected to increasing resilience.",
            "impact": "The existing K-Means/MLP/SHAP/recommendation contract is incompatible with proposed revised score definitions and distributions.",
            "required_evidence": "After source blockers are resolved and new field-ready research data are collected, build new versioned scores and independently retrain/validate models.",
            "status": "BLOCKS_PRODUCTION_MODEL",
        },
        {
            "blocker_id": "B05",
            "scope": "Savings derivation route state",
            "evidence": "saved reconciles on 102,954 observed rows with zero mismatches, but raw labelled values do not preserve all not-asked/coverage distinctions needed in a new bank form; the available questionnaire extract does not print a distinct FIN17F filter.",
            "impact": "The respondent-facing implementation must preserve source states and only emit `saved=0` under a documented covered negative path.",
            "required_evidence": "Authoritative FIN17F route; explicit route/coverage states for FIN17B and FIN18; survey coverage/version metadata.",
            "status": "IMPLEMENTATION_GATE",
        },
        {
            "blocker_id": "B06",
            "scope": "Digital Safety / questionnaire coverage",
            "evidence": "The official questionnaire labels CON23 as Total Sample, while the labelled microdata has 64,663 nonmissing CON23 responses and 79,427 system-missing rows. The other selected phone-safety items also have high missingness and require country/wave availability review.",
            "impact": "Observed Digital Safety coverage (44.84% reaching at least two mapped items) is not a verified target-population coverage estimate; blanks cannot be assumed to be skips, negatives, or unavailable items.",
            "required_evidence": "Authoritative economy/wave questionnaire availability and respondent-level route metadata for CON18/19/21/23, plus reconciliation of the CON23 total-sample filter with observed missingness.",
            "status": "UNRESOLVED",
        },
    ]
    _write_csv("588_unresolved_source_blockers.csv", blockers)

    summary = {
        "stage": "2O-AI",
        "purpose": "Evidence-only reduced feature proposal; no form or production model changes.",
        "raw_microdata_rows": total,
        "raw_microdata_columns": len(headers),
        "original_model_input_count": len(INPUT_VARIABLES),
        "original_scored_indicator_count": sum(len(items) for items in SCORE_DIMENSIONS.values()),
        "proposed_scored_indicator_count": sum(len(items) for items in PROPOSED_DIMENSIONS.values()),
        "proposed_scored_indicators_by_dimension": {
            NAMES[feature]: items for feature, items in PROPOSED_DIMENSIONS.items()
        },
        "minimum_valid_items_per_dimension": PROPOSED_MINIMUMS,
        "proposed_five_dimension_design_status": "RESEARCH_PROPOSAL_WITH_UNRESOLVED_COVERAGE_AND_ROUTE_VALIDATION",
        "field_ready": False,
        "existing_model_compatible": False,
        "existing_research_artifacts_modified": False,
        "model_recommendation": {
            "new_version": "component02_direct_source_kmeans_k5_stage2oai_v1",
            "action": "Do not load existing K-Means, supervised MLP, SHAP background/explainer, reference means, or recommendations for revised scores. After blockers close, generate a new research cohort, compare k=4 and k=5, assess clustering suitability/stability, retrain K-Means, stratified-CV MLP surrogate, SHAP explanations and profile-aware recommendation references.",
        },
        "blocker_ids": [item["blocker_id"] for item in blockers],
        "report_files": [
            "580_final_proposed_feature_register.csv",
            "581_source_question_mapping.csv",
            "582_dimension_scoring_specification.csv",
            "583_coverage_and_missingness.csv",
            "584_proposed_dimension_coverage.csv",
            "585_digital_usage_route_reconciliation.csv",
            "586_alternative_direct_indicator_review.csv",
            "589_direct_question_candidate_inventory.csv",
            "587_original_vs_reduced_design.csv",
            "588_unresolved_source_blockers.csv",
            "590_research_feature_redesign_report.md",
            "591_stage2oai_summary.json",
        ],
    }
    (OUT / "591_stage2oai_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = f"""# Component 02 Research Feature Redesign (Stage 2O-AI)

## Decision

This is a **proposed research design, not a field-ready or completed assessment**. It retains all five dimensions and proposes 16 scored indicators, reduced from 18 scored indicators in the original 19-input contract (CON1 was contextual only). Each proposed dimension has at least two source-defined indicators, but Financial Access empirical coverage and Digital Financial Usage route reconciliation remain unresolved. No frontend, production scorer, saved model, or validated research artifact was changed.

## Proposed design

| Dimension | Proposed indicators | Minimum |
|---|---|---:|
| Digital Connectivity | `con1`, `internet_use` (derived from CON24/25), `con9`, `con12` | 2 |
| Financial Access | `fin1` (direct FIN1), `fin2` (direct FIN2) | 2 |
| Digital Financial Usage | `fin25e2` (FIN25E_2), `fin26a` (FIN26A), `fin26b` (FIN26B) | 2 |
| Digital Safety | `con18`, `con19`, `con21` (reverse), `con23` (reverse) | 2 |
| Financial Resilience | `saved` (derive from FIN17A/B/C/F and FIN18), `fin24a`, `fin24b` (corrected direction) | 2 |

Each score is the unweighted arithmetic mean of mapped substantive items if at least two are valid. DK/refusal, missing, not asked, not applicable, and unverified coverage contribute no mapped item and remain distinct response states.

## Evidence and coverage

- Raw labelled microdata contains {total:,} respondents and {len(headers)} columns.
- `fin1`/WP19548_R is absent. The official questionnaire verifies the question and total-sample route, but respondent-level FIN1 coverage, distribution, and missingness cannot be computed. Do not substitute `account_fin` or `account`: the official R construction includes debit-card and marginal payment signals.
- FIN25E_2 and FIN26A/B are official direct questions with the filter FIN1=Yes OR FIN2=Yes OR FIN12_13=Yes. The labelled CSV lacks FIN1 and FIN12_13. Existing Stage 2N reconciliation against the `account_fin OR account_mob` proxy found 3,541 FIN26A and 3,544 FIN26B substantive responses outside that proxy. It is a discrepancy, not evidence to alter the official filter.
- `fin2` has {143247:,} substantive yes/no responses in the labelled microdata. All raw field-level counts and missingness are in `583_coverage_and_missingness.csv`; missingness does not distinguish skipped from unanswered.
- Digital Safety has 64,606 respondents with at least two observed mapped items (44.84% of all rows). CON23 is documented as total-sample in the questionnaire, but 79,427 labelled rows are system-missing; country/wave availability and route reconciliation remain open.
- The official `saved` construction was previously reconciled on 102,954 observed rows with zero mismatches. A new form must retain route and coverage states and must not convert an unasked savings item to No.
- The source-question mapping splits CON24/25 and each saved component into separate exact question rows. FIN17F's available questionnaire extract does not print a distinct filter; its route is explicitly unresolved rather than inferred.
- The candidate inventory reviews additional direct connectivity, access, usage, and safety questions (including CON13/26, FIN10, FIN3, FIN25E_1, FIN27-29, FIN31A/B, FIN34B, FIN39B, FIN43B, and CON22). It records full-cohort labelled counts only; those counts are not route-adjusted coverage and candidate yes/no mappings are not approved score rules.

## Comparison with original design

The original 19 inputs include constructed scores/indicators whose source-level form derivation is incomplete or impractical. The proposed 16 indicators replace the account and broad transaction composites with direct questionnaire items, add CON1 as a scored connectivity feature, and correct the ordering of FIN24B. Digital Safety mappings stay unchanged. See `587_original_vs_reduced_design.csv`, `586_alternative_direct_indicator_review.csv`, and `589_direct_question_candidate_inventory.csv`.

## Model compatibility

**Not compatible.** Connectivity adds CON1; access replaces the `account`/`account_mob`/`fin2` score definition with direct FIN1/FIN2; usage replaces five constructed composites with FIN25E_2/FIN26A/B; resilience reverses the original FIN24B direction. This changes the score definitions and distributions, even though the final clustering matrix remains five dimension scores.

Do not use old centroids, the old MLP, SHAP background/explainer, reference means, or recommendation profile context. Once blockers close and revised scores are empirically available, create version `component02_direct_source_kmeans_k5_stage2oai_v1`; rebuild the feature dataset and descriptive references; assess clustering suitability and stability; compare k=4/k=5; refit K-Means; retrain and stratified-cross-validate the MLP surrogate; regenerate SHAP; and regenerate profile/gap/recommendation artifacts. This investigation did not perform those steps.

## Unresolved blockers

1. FIN1 direct respondent responses are not present in the public labelled CSV; raw missingness and score distribution cannot be validated.
2. The direct digital-use items' questionnaire eligibility uses FIN1/FIN2/FIN12_13, but FIN1/FIN12_13 source responses are missing and observed item records conflict with the account-output proxy.
3. Original wage/transfer macro definitions and some upstream constructed-variable inputs remain unavailable; do not ask officers to enter constructed codes or proxy them.
4. `saved` new-form route states/coverage must be captured explicitly, and the FIN17F route must be confirmed.
5. Digital Safety item universe/coverage must be reconciled, especially the CON23 total-sample filter against observed missingness.
6. Revised model scores are incompatible with all existing saved model and reference artifacts.

## Recommendation

Advance the proposed source questions as a **versioned research instrument for validation**, not as a production assessment. Resolve FIN1 coverage and the FIN25E/FIN26 route discrepancy using authorized item-level source responses or authoritative World Bank clarification. Then score a new research sample with explicit response states, test per-dimension coverage and measurement behavior, freeze the revised score contract, and train a new model suite. Until those checks pass, report unavailable dimensions honestly and do not claim a completed five-dimensional model.

Source inventory: official Global Findex 2025 questionnaire and connectivity questionnaire; official variable naming script; `AD_2024.R`, `Findex_Questionnaire.R`, `Time_Series_Variables.R`, `Constructed_Variables.R`; Stage 2O-Y/Z source recovery; Stage 2N account/phone routing diagnostics; Stage 2O-AG input-contract review; Stage 2O-AH reduced-feature audit. See the CSV registers for per-item evidence, mapping, respondent counts, and references.
"""
    (OUT / "590_research_feature_redesign_report.md").write_text(report, encoding="utf-8")
    print(f"Stage 2O-AI reports written to {OUT}")
    print(f"Rows: {total:,}; proposed scored indicators: {summary['proposed_scored_indicator_count']}")
    print(f"Field ready: {summary['field_ready']}; model compatible: {summary['existing_model_compatible']}")


if __name__ == "__main__":
    main()
