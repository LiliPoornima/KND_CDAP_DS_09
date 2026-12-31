"""Read-only Experiment 04 assessment pipeline."""
import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal
from uuid import uuid4

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from .contract import fields, states
from .explain import explain_assessment
from .recommendations import recommend
from .scores import DIMS, ITEMS

ROOT = Path(__file__).resolve().parents[4]
REPORT = ROOT/"outputs/financial_inclusion/experiment_04"
FORM = ROOT/"frontend/financial_inclusion/experiment_04/questions.json"
LOG = logging.getLogger(__name__)
VERSION = "04.4"


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scoring_schema_version: Literal["04.1"]
    answers: dict[str, StrictInt | None] = Field(max_length=17)
    nonresponse: dict[str, Literal["unknown", "refused"]] = Field(default_factory=dict, max_length=17)


class Dimension(BaseModel):
    points: float | None
    reference: float
    gap: float | None
    evidence: list[str]


class Recommendation(BaseModel):
    rule: str
    dimension: str
    fields: list[str]
    reasons: list[str]
    gap_points: float | None
    action: str


class Contributor(BaseModel):
    dimension: str
    score: float
    contribution: float
    direction: Literal["raises", "lowers"]


class ShapExplanation(BaseModel):
    scale: Literal["raw class logit"]
    base: float
    output: float
    contributions: dict[str, float]
    top: list[Contributor]
    interpretation: str


class Assignment(BaseModel):
    profile: str
    distance: float
    runner_up: str
    runner_up_name: str
    next_distance: float
    margin: float
    signed_difference: dict[str, float]
    squared_distance: dict[str, float]
    interpretation: str
    status: Literal["explained", "disagreement", "unavailable"]
    shap: ShapExplanation | None


class AssessmentResponse(BaseModel):
    assessment_id: str
    assessment_version: str
    model_version: str
    scoring_schema_version: str
    status: Literal["complete", "partial"]
    partial: bool
    profile_id: str | None
    profile_name: str | None
    dimensions: dict[str, Dimension]
    top_gaps: list[str]
    states: dict[str, str]
    applicable: int | None
    excluded_activities: list[str]
    summary: str
    evidence: Assignment | None
    recommendations: list[Recommendation]
    disclaimer: str


class InvalidAnswers(ValueError):
    def __init__(self, issues):
        self.issues = issues
        super().__init__("Invalid assessment responses")


def validate(request):
    answers = request.answers
    issues = {}
    for k, v in answers.items():
        if k in fields and v is not None and v not in fields[k]["options"]:
            issues[k] = "Choose a listed response code."
    if issues:
        raise InvalidAnswers(issues)
    reasons = states(pd.DataFrame([{k:v for k,v in answers.items() if k in fields}], index=[0])).iloc[0]
    for k in answers.keys() | request.nonresponse.keys():
        if k not in fields:
            issues[k] = "Use a field from the Experiment 04 form."
        elif reasons[k] == "route_conflict":
            issues[k] = "Clear this answer or correct its parent response."
        elif reasons[k] == "confirm_account":
            issues[k] = "Confirm account ownership and the ATM or debit card answer."
        elif k in request.nonresponse and reasons[k] not in (
                "missing", "unknown_or_refused", request.nonresponse[k]):
            issues[k] = "Nonresponse conflicts with the answer or question routing."
    if issues:
        raise InvalidAnswers(issues)


def matches_digest(raw, expected):
    # Git checkouts may normalize the original Windows release's line endings.
    lf = raw.replace(b"\r\n", b"\n")
    return any(hashlib.sha256(data).hexdigest() == expected
               for data in (lf, lf.replace(b"\n", b"\r\n")))


@lru_cache(maxsize=1)
def release():
    form_bytes = FORM.read_bytes()
    form = json.loads(form_bytes)
    raw = (REPORT/"batch02/model.json").read_bytes()
    model = json.loads(raw)
    selection = json.loads((REPORT/"batch03/selection.json").read_bytes())
    if (form["version"] != "04.1" or form["fields"] != json.loads(json.dumps(fields))
            or not matches_digest(form_bytes, model["form_sha256"])
            or not matches_digest(raw, selection["teacher"])
            or model["dimensions"] != DIMS or model["indicators"] != ITEMS
            or selection["classes"] != [p["id"] for p in model["profiles"]]):
        raise ValueError("Assessment contract mismatch")
    try:
        linear = json.loads((REPORT/"batch03/linear_shap.json").read_bytes())
        if (not isinstance(linear, dict) or linear.get("teacher") != selection["teacher"]
                or linear.get("model") != selection["files"]["logistic"]
                or selection["selected"] != "logistic" or linear.get("scale") != "raw class logit"
                or linear.get("passed") is not True):
            linear = None
    except (OSError, ValueError):
        linear = None
    return form, model, linear


def run(request):
    validate(request)
    form, model, linear = release()
    result = explain_assessment(request.answers, model, linear, request.nonresponse)
    profile = result["profile"]
    names = {p["id"]:p["name"] for p in model["profiles"]}
    evidence = result["evidence"]
    if evidence:
        evidence["margin"] = evidence["next_distance"] - evidence["distance"]
        evidence["runner_up_name"] = names[evidence["runner_up"]]
        evidence["interpretation"] = "A smaller distance margin means the two closest profiles are more similar in distance."
        if evidence["shap"]:
            evidence["shap"]["interpretation"] = "Contributions raise or lower the assigned profile’s raw class logit. They are not probabilities."
    actions = recommend(request.answers, result)
    for dim in DIMS:
        result["dimensions"].setdefault(dim, dict(points=None, reference=model["reference"][dim]*100,
                                                  gap=None, evidence=[]))
    result.update(status="partial" if result["partial"] else "complete",
                  profile_id=result.pop("profile"), profile_name=names.get(profile),
                  assessment_id=str(uuid4()), scoring_schema_version=form["version"],
                  model_version=model["version"], assessment_version=VERSION,
                  recommendations=actions, excluded_activities=[
                      k for k,s in result["states"].items() if s == "not_applicable"],
                  disclaimer="This module identifies digital financial inclusion support needs. It does not determine creditworthiness, loan eligibility or approval.")
    LOG.info("assessment=%s version=%s status=%s explanation=%s", result["assessment_id"],
             VERSION, result["status"], evidence["status"] if evidence else "partial")
    return result
