"""Versioned Component 02 source-response scoring endpoint."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from scripts.financial_inclusion.c02_stage2o_t_customer_profile_pipeline import (
    FEATURE_ORDER,
    INPUT_VARIABLES,
    MIN_VALID_ITEMS_BY_DIMENSION,
    predict_customer_profile,
)
from scripts.financial_inclusion.c02_stage2o_u_shap_explainer import (
    explain_customer_profile,
)
from scripts.financial_inclusion.c02_stage2o_v_recommendation_engine import (
    generate_customer_recommendations,
)

router = APIRouter(prefix="/api/component02/v1", tags=["component02-assessment"])

FORM_SCHEMA_VERSION = "2O-Y-v2.0"
ASSESSMENT_CONTRACT_VERSION = "2O-AG-DESIGN-A-PARTIAL-v1.0"
RESPONSE_CODES: dict[str, set[int]] = {
    "con1": {1, 2, 3, 4},
    "con9": {1, 2, 8, 9},
    "con12": {1, 2, 3, 4, 7, 8, 9},
    "con24": {1, 2, 3, 4},
    "con25": {1, 2, 8, 9},
    "fin2": {1, 2, 3, 4},
    "con18": {1, 2, 8, 9},
    "con19": {1, 2, 8, 9},
    "con21": {1, 2, 8, 9},
    "con23": {1, 2, 8, 9},
    "fin24": set(range(1, 10)),
    "fin24a": set(range(1, 6)),
    "fin24b": set(range(1, 7)),
}

MODEL_VARIABLES = tuple(INPUT_VARIABLES)

SOURCE_BLOCKERS = [
    {
        "dimension": "Financial Access",
        "variable": "account",
        "source": "acc24any, acc24fin, acc24mob, i24, m24 and account/payment source items",
        "reason": "The current form collects only fin2. The official account construction needs the eligibility flags and account/payment source items, which are not collected.",
        "missing_source_document": "The authoritative questionnaire instrument and complete source-item routing for FIN1/account and the i24/m24 eligibility branches.",
    },
    {
        "dimension": "Financial Access",
        "variable": "account_mob",
        "source": "m24, FIN12, and mobile account/payment signals",
        "reason": "The official construction depends on mobile-account eligibility, filtered FIN12, and mobile payment-receipt signals. Those raw inputs and routes are absent from the current form.",
        "missing_source_document": "The authoritative questionnaire instrument and complete mobile-account eligibility/source-item routing.",
    },
    {
        "dimension": "Digital Financial Usage",
        "variable": "anydigpayment",
        "source": "ts_digpay_imputed, FIN3/FIN12/payment modules, findex_q and eligibility inputs",
        "reason": "The versioned composite requires source items and survey-module/version flags not collected in the current form; no single direct answer is an approved substitute.",
        "missing_source_document": "The authoritative questionnaire instrument with the complete digital-payment module, Q5 branch, eligibility flags, and routes.",
    },
    {
        "dimension": "Digital Financial Usage",
        "variable": "pay_utilities",
        "source": "FIN30, FIN31A-D, i24/m24 and nested routes",
        "reason": "The approved category formula depends on the routed utility-payment items and eligibility inputs, none of which are collected in the current form.",
        "missing_source_document": "The authoritative questionnaire instrument containing FIN30/FIN31A-D verbatim wording, response codes, and nested skip logic.",
    },
    {
        "dimension": "Digital Financial Usage",
        "variable": "domestic_remittances",
        "source": "FH1/FIN28, FH2/FIN29, findex_q and source-specific filters",
        "reason": "The source construction requires separate send/receive responses and questionnaire-version handling absent from the current form.",
        "missing_source_document": "The authoritative questionnaire instrument containing the remittance items, response codes, version routing, and source-specific filters.",
    },
    {
        "dimension": "Digital Financial Usage",
        "variable": "receive_wages",
        "source": "ts_wg_dig, ts_wg_cashonly, ts_wg_any",
        "reason": "The upstream official macro definitions remain unresolved; this output is excluded from active scoring.",
        "missing_source_document": "An authoritative World Bank definition of all ts_wg_* macros, including precedence, universe, routes, and missing rules.",
    },
    {
        "dimension": "Digital Financial Usage",
        "variable": "receive_transfers",
        "source": "ts_gt_dig, ts_gt_cashonly, ts_gt_any",
        "reason": "The upstream official macro definitions remain unresolved; this output is excluded from active scoring.",
        "missing_source_document": "An authoritative World Bank definition of all ts_gt_* macros, including precedence, universe, routes, and missing rules.",
    },
    {
        "dimension": "Financial Resilience",
        "variable": "saved",
        "source": "FIN17A/B/C/F, FIN18 and survey coverage",
        "reason": "The verified OR/coverage construction is not scored because the source items are not present in the customer form and verbatim prompts/routing are incomplete.",
        "missing_source_document": "The authoritative questionnaire instrument containing FIN17A/B/C/F and FIN18 verbatim wording, coverage, and routing.",
    },
]
DIMENSION_NAMES = {
    "connectivity__score": "Digital Connectivity",
    "financial_access__score": "Financial Access",
    "digital_financial_usage__score": "Digital Financial Usage",
    "digital_safety__score": "Digital Safety",
    "financial_resilience__score": "Financial Resilience",
}
DIMENSION_BLOCKED_REASONS = {
    "financial_access__score": (
        "Only fin2 is collected and verified. account and account_mob require their documented "
        "source inputs and eligibility flags; one valid item is below the two-item minimum."
    ),
    "digital_financial_usage__score": (
        "No verified digital-usage model input is collected. receive_wages and receive_transfers "
        "remain excluded, and the other constructed inputs lack their required source responses/routes."
    ),
}


class Component02Response(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: Literal[
        "ANSWERED",
        "MISSING",
        "NOT_ASKED",
        "NOT_APPLICABLE",
        "DON'T_KNOW",
        "REFUSED",
    ]
    code: StrictInt | None = None

    @model_validator(mode="after")
    def code_matches_state(self):
        if self.state == "ANSWERED" and self.code is None:
            raise ValueError("ANSWERED responses require their original integer response code.")
        if self.state != "ANSWERED" and self.code is not None:
            raise ValueError("Missing, not-asked and not-applicable states cannot carry a response code.")
        return self


class Component02AssessmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    application_reference: str = Field(min_length=1, max_length=80)
    form_schema_version: Literal["2O-Y-v2.0"]
    responses: dict[str, Component02Response]

    @model_validator(mode="after")
    def validate_contract_and_routing(self):
        expected = set(RESPONSE_CODES)
        received = set(self.responses)
        if received != expected:
            missing = sorted(expected - received)
            extra = sorted(received - expected)
            raise ValueError(f"Response fields do not match the approved form contract; missing={missing}; extra={extra}.")

        for variable, response in self.responses.items():
            if response.state == "ANSWERED" and response.code not in RESPONSE_CODES[variable]:
                raise ValueError(f"Unsupported response code for {variable}: {response.code}.")

        def require_not_asked_when(condition_is_false: bool, key: str):
            if condition_is_false and self.responses[key].state != "NOT_ASKED":
                raise ValueError(f"{key} must be NOT_ASKED when its questionnaire route is not applicable.")

        con1 = self.responses["con1"]
        has_phone = con1.state == "ANSWERED" and con1.code == 1
        for key in ("con9", "con12", "con18", "con21", "con23"):
            require_not_asked_when(not has_phone, key)

        con18 = self.responses["con18"]
        has_phone_lock = has_phone and con18.state == "ANSWERED" and con18.code == 1
        require_not_asked_when(not has_phone_lock, "con19")

        con24 = self.responses["con24"]
        internet_follow_up_needed = con24.state == "ANSWERED" and con24.code in {2, 3, 4}
        require_not_asked_when(not internet_follow_up_needed, "con25")

        fin24 = self.responses["fin24"]
        can_raise_emergency_money = fin24.state == "ANSWERED" and fin24.code in {1, 2, 3, 4, 5, 6}
        require_not_asked_when(not can_raise_emergency_money, "fin24a")
        return self


def _response_code(response: Component02Response) -> int | None:
    return response.code if response.state == "ANSWERED" else None


def derive_internet_use(
    con24: Component02Response,
    con25: Component02Response,
) -> int | None:
    """Apply the reconciled CON24/CON25 formula without coercing nonresponse to No."""
    con24_code = _response_code(con24)
    con25_code = _response_code(con25)
    if con24_code == 1 or con25_code == 1:
        return 1
    if con24_code in {2, 3, 4} and con25_code == 2:
        return 0
    return None


def _build_model_inputs(
    responses: dict[str, Component02Response],
) -> dict[str, int | None]:
    inputs: dict[str, int | None] = {variable: None for variable in MODEL_VARIABLES}
    for variable in (
        "con1", "con9", "con12", "fin2", "con18", "con19", "con21", "con23",
        "fin24a", "fin24b",
    ):
        inputs[variable] = _response_code(responses[variable])
    inputs["internet_use"] = derive_internet_use(
        responses["con24"],
        responses["con25"],
    )
    return inputs


def _dimension_results(prediction: dict) -> dict[str, dict]:
    scores = prediction["dimension_scores"]
    counts = prediction["dimension_valid_item_counts"]
    results: dict[str, dict] = {}

    for feature in FEATURE_ORDER:
        score = scores[feature]
        count = counts[feature]
        minimum = MIN_VALID_ITEMS_BY_DIMENSION[feature]

        if score is not None and count >= minimum:
            status = "scored"
            reason = None
        else:
            status = "unavailable"
            reason = DIMENSION_BLOCKED_REASONS.get(
                feature,
                (
                    f"Only {count} valid mapped items are available; "
                    f"at least {minimum} are required."
                ),
            )

        results[feature] = {
            "dimension": DIMENSION_NAMES[feature],
            "status": status,
            "score": score,
            "valid_item_count": count,
            "minimum_valid_items": minimum,
            "unavailable_reason": reason,
        }

    return results


def _authoritative_dimension_gaps(
    dimension_results: dict[str, dict],
    recommendation_gaps: dict[str, dict],
) -> dict[str, dict]:
    """Use each dimension card as the authoritative score/status source."""
    gaps: dict[str, dict] = {}
    dimension_keys = {
        "connectivity__score": "connectivity",
        "financial_access__score": "financial_access",
        "digital_financial_usage__score": "digital_financial_usage",
        "digital_safety__score": "digital_safety",
        "financial_resilience__score": "financial_resilience",
    }
    for feature, result in dimension_results.items():
        dimension_key = dimension_keys[feature]
        gap = recommendation_gaps.get(dimension_key, {})
        scored = result["status"] == "scored" and result["score"] is not None
        score = result["score"] if scored else None
        count = result["valid_item_count"] if scored else None
        reference = gap.get("cohort_reference_mean")
        signed_gap = gap.get("cohort_relative_gap")
        if not scored:
            signed_gap = None
            direction = "unavailable"
        elif reference is not None and score is not None:
            signed_gap = float(reference - score)
            if score > reference:
                direction = "above"
            elif score < reference:
                direction = "below"
            else:
                direction = "equal"
        else:
            direction = "unavailable"
        gaps[dimension_key] = {
            "dimension": dimension_key,
            "dimension_score_column": feature,
            "assessment_status": "scored" if scored else "insufficient_data",
            "score": score,
            "valid_item_count": count,
            "cohort_reference_mean": reference,
            "cohort_relative_gap": signed_gap,
            "nonnegative_shortfall": max(0.0, float(signed_gap)) if signed_gap is not None else None,
            "direction": direction,
        }
    return gaps


@router.post("/assess")
def assess_component02(payload: Component02AssessmentRequest) -> dict:
    """Score verified source responses; withhold profiles when any dimension is unavailable."""
    model_inputs = _build_model_inputs(payload.responses)
    prediction = predict_customer_profile(model_inputs)
    dimension_results = _dimension_results(prediction)
    unavailable = [
        result["dimension"]
        for result in dimension_results.values()
        if result["status"] == "unavailable"
    ]

    if prediction["status"] == "success":
        shap_result = explain_customer_profile(
            prediction,
            class_id=prediction["cluster_id"],
        )
        shap = {"available": True, **shap_result}
        recommendation_result = generate_customer_recommendations(
            prediction,
            shap_explanation=shap,
        )
        profile = {
            "cluster_id": prediction["cluster_id"],
            **recommendation_result["profile"],
        }
        profile_unavailable_reason = None
        status = "success"
    else:
        shap = {
            "available": False,
            "reason": (
                "The saved five-feature SHAP model cannot explain an incomplete five-dimensional "
                f"assessment. Unavailable dimensions: {', '.join(unavailable)}."
            ),
        }
        recommendation_result = generate_customer_recommendations(prediction)
        profile = None
        profile_unavailable_reason = (
            "The original K-Means model requires all five scores. "
            f"Unavailable dimensions: {', '.join(unavailable)}."
        )
        status = (
            "partial_assessment"
            if len(unavailable) < len(FEATURE_ORDER)
            else "insufficient_data"
        )

    dimensions_scored = len(FEATURE_ORDER) - len(unavailable)
    message = (
        "All five Scenario A dimensions were scored and the original K-Means profile was assigned."
        if status == "success"
        else (
            f"Calculated {dimensions_scored} of {len(FEATURE_ORDER)} dimension scores from verified "
            "source responses. No overall profile was assigned."
        )
    )
    authoritative_gaps = _authoritative_dimension_gaps(
        dimension_results,
        recommendation_result["dimension_assessment"],
    )
    return {
        "status": status,
        "application_reference": payload.application_reference,
        "form_schema_version": FORM_SCHEMA_VERSION,
        "assessment_contract_version": ASSESSMENT_CONTRACT_VERSION,
        "model_variables": list(MODEL_VARIABLES),
        "model_variable_count": len(MODEL_VARIABLES),
        "source_responses": {
            variable: response.model_dump()
            for variable, response in payload.responses.items()
        },
        "model_inputs": model_inputs,
        "dimensions": dimension_results,
        "dimension_scores": prediction["dimension_scores"],
        "dimension_valid_item_counts": prediction["dimension_valid_item_counts"],
        "profile": profile,
        "profile_unavailable_reason": profile_unavailable_reason,
        "kmeans": {
            "model_stage": "2O-S",
            "cluster_count": 5,
            "used": status == "success",
            "unavailable_reason": profile_unavailable_reason,
        },
        "gaps": authoritative_gaps,
        "shap": shap,
        "recommendation_status": recommendation_result["status"],
        "recommendations": recommendation_result["recommendations"],
        "recommendation_limitations": recommendation_result["limitations"],
        "source_blockers": SOURCE_BLOCKERS,
        "message": message,
    }
