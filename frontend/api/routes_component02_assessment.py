"""Versioned, non-persistent Component 02 assessment contract.

This route validates the AF5 source-answer structure. It deliberately returns
NOT_READY while authoritative constructed-variable sources are unavailable; it
never delegates to the legacy eight-input Financial Inclusion endpoint.
"""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator


router = APIRouter(prefix="/api/component02/v1", tags=["component02-assessment"])

FORM_SCHEMA_VERSION = "2O-Y-v2.0"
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
    "receive_wages": set(range(1, 6)),
    "receive_transfers": set(range(1, 6)),
}

MODEL_VARIABLES = (
    "con1", "internet_use", "con9", "con12", "account", "account_mob", "fin2",
    "anydigpayment", "pay_utilities", "receive_wages", "receive_transfers",
    "domestic_remittances", "con18", "con19", "con21", "con23", "saved",
    "fin24a", "fin24b",
)

SOURCE_BLOCKERS = [
    {
        "variable": "receive_wages",
        "source": "ts_wg_dig, ts_wg_cashonly, ts_wg_any",
        "reason": "The exact official macro definitions and input/routing recipe were not present in the public source package inspected.",
    },
    {
        "variable": "receive_transfers",
        "source": "ts_gt_dig, ts_gt_cashonly, ts_gt_any",
        "reason": "The exact official macro definitions and input/routing recipe were not present in the public source package inspected.",
    },
    {
        "variable": "other constructed inputs",
        "source": "account, account_mob, anydigpayment, pay_utilities, domestic_remittances, saved",
        "reason": "Their construction definitions are documented to differing degrees, but all required source questions and routing are not collected in the current approved form.",
    },
]


class Component02Response(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: Literal["ANSWERED", "MISSING", "NOT_ASKED", "NOT_APPLICABLE"]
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
    responses: dict[str, Component02Response] = Field(min_length=15, max_length=15)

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


@router.post("/assess")
def assess_component02(payload: Component02AssessmentRequest) -> dict:
    """Validate then fail explicitly closed while the 19-variable contract is blocked."""
    return {
        "status": "NOT_READY",
        "application_reference": payload.application_reference,
        "form_schema_version": FORM_SCHEMA_VERSION,
        "model_variables": list(MODEL_VARIABLES),
        "model_variable_count": len(MODEL_VARIABLES),
        "source_blockers": SOURCE_BLOCKERS,
        "scores": None,
        "profile": None,
        "gaps": None,
        "shap": None,
        "recommendations": [],
        "message": (
            "No customer assessment was calculated. The official wage and transfer macro definitions "
            "remain unresolved and the complete source-question contract is not available. Responses "
            "were validated but were not persisted."
        ),
    }
