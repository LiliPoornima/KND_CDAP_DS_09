"""Shared source, scoring, and output definitions for the account-proxy study."""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PIPELINE_NAME = "component02_direct_source_kmeans_stage2oai_accountproxy_v1"
SCORE_CONTRACT_VERSION = f"{PIPELINE_NAME}:equal_item_mean:min_1_v1"
RAW_FILE = (
    ROOT
    / "data"
    / "financial_inclusion"
    / "raw"
    / "findex_microdata_2025_labelled_update112425.csv"
)
DATA_DIR = ROOT / "data" / "financial_inclusion" / "research" / PIPELINE_NAME
MODEL_DIR = DATA_DIR / "models"
REPORT_DIR = (
    ROOT
    / "outputs"
    / "financial_inclusion"
    / "reports"
    / "61_component02_accountproxy_v1"
)
DATASET_FILE = DATA_DIR / "feature_selected_cohort.csv"
DIMENSIONS = {
    "Digital Connectivity": ("con1", "internet_use", "con9", "con12"),
    "Financial Access": ("account_fin", "fin2"),
    "Digital Financial Usage": ("fin25e2", "fin26a", "fin26b"),
    "Digital Safety": ("con18", "con19", "con21", "con23"),
    "Financial Resilience": ("saved", "fin24a", "fin24b"),
}
MINIMUM_VALID_INDICATORS = 1

RESPONSE_MAPPINGS: dict[str, dict[int, float]] = {
    "con1": {1: 1.0, 2: 0.0},
    "internet_use": {0: 0.0, 1: 1.0},
    "con9": {1: 1.0, 2: 0.0},
    "con12": {1: 1.0, 2: 0.75, 3: 0.5, 4: 0.25, 7: 0.0},
    "account_fin": {0: 0.0, 1: 1.0},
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
    "fin24b": {1: 0.0, 2: 1.0 / 3.0, 3: 2.0 / 3.0, 4: 1.0},
}

FEATURE_SOURCE: dict[str, dict[str, str]] = {
    "con1": {
        "question_id": "CON1",
        "question": "Do you have a mobile phone that you use to make and receive PERSONAL calls?",
        "route": "Total sample.",
        "verification": "DIRECT_QUESTION_AND_RESPONSE_COLUMN_VERIFIED",
        "reason": "Direct phone ownership item; Yes=1 and No=0.",
    },
    "internet_use": {
        "question_id": "CON24; CON25",
        "question": (
            "CON24: Have you used the Internet in the past seven days, whether on a "
            "mobile phone, a computer, or some other device? CON25: Did you use the "
            "Internet in the PAST THREE MONTHS?"
        ),
        "route": "Ask CON25 when CON24 is 2, 3, or 4; this score uses CON25 only when CON24=2.",
        "verification": "DIRECT_SOURCE_ITEMS_PRESENT; CONSERVATIVE_DERIVATION",
        "reason": "Derived only from substantive CON24/CON25 responses; non-substantive cases stay missing.",
    },
    "con9": {
        "question_id": "CON9",
        "question": "Is the main mobile phone you use a smartphone or a basic text phone?",
        "route": "Ask if CON1=1.",
        "verification": "QUESTION_AND_ROUTE_VERIFIED",
        "reason": "Direct phone capability indicator.",
    },
    "con12": {
        "question_id": "CON12",
        "question": "How frequently do you use a mobile phone? Daily, weekly, monthly, or less than once a month?",
        "route": "Ask if CON1=1.",
        "verification": "QUESTION_AND_ROUTE_VERIFIED",
        "reason": "Direct ordered use-frequency indicator.",
    },
    "account_fin": {
        "question_id": "CONSTRUCTED acc24fin",
        "question": (
            "No single questionnaire item. Officially constructed as Yes if any "
            "listed formal-institution source item is Yes; otherwise No for the 2024 wave."
        ),
        "route": (
            "Global Findex AD_2024.R: WP19548_R, WP14888_R, WP19516_R, WP19508_R, "
            "WP19523_R, WP21389_R, WP21385_R, WP19504_R, WP21393_R."
        ),
        "verification": "PUBLISHED_CONSTRUCT_VERIFIED; NOT_A_FIN1_EQUIVALENT",
        "reason": "Accepted only as the explicitly authorized account-fin proxy; not a direct officer-form answer.",
    },
    "fin2": {
        "question_id": "FIN2 / WP14888_R",
        "question": (
            "A debit or ATM card is a card connected to an account that allows you "
            "to withdraw money or buy things, and the money is taken out of THAT "
            "ACCOUNT right away. Do you, personally, have a debit or ATM card? "
            "INTERVIEWER: The respondent must CURRENTLY have a debit or ATM card."
        ),
        "route": "Total sample.",
        "verification": "DIRECT_QUESTION_AND_LABELLED_RESPONSES",
        "reason": "Direct financial access indicator.",
    },
    "fin25e2": {
        "question_id": "FIN25E_2 / WP24005",
        "question": "In the PAST 12 MONTHS, did you use a mobile phone or card to pay for ANY IN-STORE purchase?",
        "route": "FIN25 stem: FIN1=1 OR FIN2=1 OR WP19480_R=1; WP19480_R is absent from labelled data.",
        "verification": "QUESTION_VERIFIED; HISTORICAL_ROUTE_PARENT_UNAVAILABLE",
        "reason": "Direct digital transaction item; retain observed answers, do not claim historical route validation.",
    },
    "fin26a": {
        "question_id": "FIN26A / WP21369_R",
        "question": (
            "FIN26 stem: In the PAST 12 MONTHS, have you, personally used a mobile "
            "phone or computer to...? Item FIN26A: Make a bill payment. INTERVIEWER: "
            "This should not include transactions made through phone calls."
        ),
        "route": "FIN26 stem: FIN1=1 OR FIN2=1 OR WP19480_R=1; WP19480_R is absent from labelled data.",
        "verification": "QUESTION_VERIFIED; HISTORICAL_ROUTE_PARENT_UNAVAILABLE",
        "reason": "Direct digital bill-payment item; retain observed answers, do not claim historical route validation.",
    },
    "fin26b": {
        "question_id": "FIN26B / WP21370_R",
        "question": (
            "FIN26 stem: In the PAST 12 MONTHS, have you, personally used a mobile "
            "phone or computer to...? Item FIN26B: Buy something online that was "
            "delivered to you. INTERVIEWER: This should not include transactions "
            "made through phone calls."
        ),
        "route": "FIN26 stem: FIN1=1 OR FIN2=1 OR WP19480_R=1; WP19480_R is absent from labelled data.",
        "verification": "QUESTION_VERIFIED; HISTORICAL_ROUTE_PARENT_UNAVAILABLE",
        "reason": "Direct digital commerce item; retain observed answers, do not claim historical route validation.",
    },
    "con18": {
        "question_id": "CON18",
        "question": "Is there a lock on the mobile phone that you use, such as a PIN, password, or fingerprint?",
        "route": "Ask if CON1=1; connectivity module coverage is limited to 75 economies in this file.",
        "verification": "QUESTION_AND_OWNER_ROUTE_VERIFIED; MODULE_COVERAGE_LIMITED",
        "reason": "Direct device-safety practice item.",
    },
    "con19": {
        "question_id": "CON19",
        "question": "Are you able to change the PIN or password on the mobile phone that you use without help?",
        "route": "Ask if CON18=1; connectivity module coverage is limited to 75 economies.",
        "verification": "QUESTION_AND_ROUTE_VERIFIED; MODULE_COVERAGE_LIMITED",
        "reason": "Direct device-control item; eligible route is observed in the labelled cohort.",
    },
    "con21": {
        "question_id": "CON21",
        "question": (
            "In the PAST 12 MONTHS, did you receive a phone call or SMS or text "
            "message on your mobile phone from someone you didn't know asking you to send money?"
        ),
        "route": "Ask if CON1=1; reverse-coded so No indicates greater safety.",
        "verification": "QUESTION_AND_OWNER_ROUTE_VERIFIED; MODULE_COVERAGE_LIMITED",
        "reason": "Direct adverse-event item; reverse-coded.",
    },
    "con23": {
        "question_id": "CON23",
        "question": (
            "In the PAST 12 MONTHS, have you received unwanted and offensive "
            "messages, photos or videos to your mobile phone?"
        ),
        "route": "Questionnaire says total sample; labelled raw answers occur only among phone owners in 75 economies.",
        "verification": "QUESTION_VERIFIED; SOURCE_UNIVERSE_CONFLICT_UNRESOLVED",
        "reason": "Retained per fixed 16-item proposal; reverse-coded, but not a harmonized all-adult feature.",
    },
    "saved": {
        "question_id": "FIN17A; FIN17B; FIN17C; FIN17F; FIN18",
        "question": (
            "Official constructed any-savings indicator from the listed source items; "
            "there is no single direct question."
        ),
        "route": (
            "FIN17B if WP19480_R=1; FIN17F if FIN17A=1 or FIN17B=1; FIN18 after "
            "the FIN17 items are not Yes. Route/state parents are incomplete in this file."
        ),
        "verification": "PUBLISHED_CONSTRUCT_PRESENT; ROUTE_RECONSTRUCTION_INCOMPLETE",
        "reason": "Retained as the published source construct; missing values are not set to No.",
    },
    "fin24a": {
        "question_id": "FIN24A / WP21377_R",
        "question": (
            "How difficult would it be for you to come up with 150,000 shillings "
            "within the NEXT 30 days? Would it be very difficult, somewhat difficult, "
            "or not difficult at all?"
        ),
        "route": "Ask if FIN24 is 1, 2, 3, 4, 5, or 6.",
        "verification": "QUESTION_AND_ROUTE_VERIFIED; COUNTRY_LOCALIZATION_REQUIRED",
        "reason": "Direct emergency-funds item; higher ease maps to higher resilience.",
    },
    "fin24b": {
        "question_id": "FIN24B / WP23999",
        "question": (
            "Suppose your household lost its main source of income. About how long "
            "could you cover expenses by using savings, borrowing, selling something "
            "you own, seeking help from family and friends, or through some other way? "
            "INTERVIEWER: If respondent says a time not included in the scale, for "
            "example, between one and two months, select the shorter time frame."
        ),
        "route": "Total sample; reverse original response order to make higher values more resilient.",
        "verification": "DIRECT_QUESTION_VERIFIED",
        "reason": "Direct financial-resilience indicator; monotonic increasing mapping.",
    },
}

class ResearchDataBlocked(RuntimeError):
    """Raised when an expected versioned research artifact is unavailable."""


def require_dataset():
    import pandas as pd

    if not DATASET_FILE.is_file():
        raise ResearchDataBlocked(
            f"Stage 12 dataset is required before downstream modeling: {DATASET_FILE}"
        )
    frame = pd.read_csv(DATASET_FILE, low_memory=False)
    expected = {
        "research_version",
        "score_contract_version",
        "respondent_id",
        "economy",
        *DIMENSIONS.keys(),
    }
    missing = sorted(expected - set(frame.columns))
    if missing:
        raise ValueError(f"Stage 12 dataset schema is incomplete: {missing}")
    if set(frame["research_version"].dropna()) != {PIPELINE_NAME}:
        raise ValueError("Stage 12 dataset version mismatch.")
    if set(frame["score_contract_version"].dropna()) != {SCORE_CONTRACT_VERSION}:
        raise ValueError("Stage 12 score contract mismatch.")
    if frame["respondent_id"].duplicated().any():
        raise ValueError("Stage 12 dataset contains duplicate respondent identifiers.")
    scores = frame[list(DIMENSIONS)]
    if scores.isna().any().any() or not scores.apply(lambda col: col.between(0, 1).all()).all():
        raise ValueError("Stage 12 dataset must contain five complete scores in [0, 1].")
    return frame
