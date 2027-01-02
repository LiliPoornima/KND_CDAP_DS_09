"""Standalone, stateless Experiment 05. No case or banking dependencies."""
import json
from functools import lru_cache
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from ..experiment_04.assessment import Request, InvalidAnswers, validate
from ..experiment_04.profiles import assess
from ..experiment_04.recommendations import recommend
from .direct import FORM, OUT, DIMS, frozen, explain
from .features import RICH
from .support import assistance

router = APIRouter(prefix="/api/component02/experiment-05",tags=["Component 02 Experiment 05"])
DESCRIPTIONS = {
    "C02-P00":"This group reports limited access, digital payment activity and phone protection.",
    "C02-P01":"This group uses financial services but reports fewer phone protection practices.",
    "C02-P02":"Phone connectivity and protection are common in this group, while account access and digital use are less common.",
    "C02-P03":"This group reports broad participation across all five dimensions. Individual support needs can still vary.",
}


class Preview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal["05.1"]
    answers: dict[str,StrictInt|None] = Field(default_factory=dict,max_length=17)
    nonresponse: dict[str,Literal["unknown","refused"]] = Field(default_factory=dict,max_length=17)
    account_fin: StrictInt|None = Field(None,ge=0,le=1)
    fin11_2: StrictInt|None = Field(None,ge=1,le=4)


@lru_cache
def support_model():
    data = json.loads((OUT/"assistance.json").read_bytes())
    if data["version"]!="05.1" or data["keys"]!=RICH or data["name"]!="logistic":
        raise ValueError("Unexpected assistance release")
    return data


@router.get("/form")
def form():
    return dict(version="05.1",fields=json.loads(FORM.read_bytes())["fields"],
                account_fin=dict(question="Do you have an account at a bank or similar institution (including a credit union or cooperative), or a debit card? Exclude mobile money alone.",
                                 options={0:"No",1:"Yes"}),
                fin11_2=dict(question="Which best describes your situation? (optional)",
                             options={1:"I could use an account independently",
                                      2:"I would need help opening an account",
                                      3:"I don’t know",4:"Prefer not to answer"},show_if={"account_fin":[0]}))


@router.post("/assess")
def preview(body:Preview,response:Response):
    response.headers["Cache-Control"]="no-store"
    answers = body.answers
    if body.account_fin==1 and answers.get("account")==0:
        raise HTTPException(422,"Confirm the bank account and any-account answers.")
    if body.account_fin==0 and answers.get("fin2")==1:
        raise HTTPException(422,"The survey counts a debit card as financial institution access. Confirm both answers.")
    if body.fin11_2 is not None and body.account_fin!=0:
        raise HTTPException(422,"The assistance response applies only without a financial institution account.")
    try:
        validate(Request(scoring_schema_version="04.1",answers=answers,nonresponse=body.nonresponse))
    except InvalidAnswers as exc:
        raise HTTPException(422,detail=exc.issues) from exc

    try:
        support = assistance(answers,body.account_fin,body.fin11_2,support_model())
    except (OSError,KeyError,TypeError,ValueError):
        support = assistance(answers,body.account_fin,body.fin11_2,None)
    try:
        model,cfg = frozen()
    except (OSError,KeyError,TypeError,ValueError):
        return dict(profile=None,assistance=support,profile_error="Profile release unavailable.")
    result = assess(answers,model,body.nonresponse)
    pid = result.pop("profile")
    names = {p["id"]:p["name"] for p in model["profiles"]}
    direct = None
    if pid:
        direct = explain({d:result["dimensions"][d]["points"]/100 for d in DIMS},model,cfg)
        if direct["assigned"]!=pid:
            raise HTTPException(503,"Profile consistency check failed.")
    actions = recommend(answers,result)
    for d in DIMS:
        result["dimensions"].setdefault(d,dict(points=None,gap=None,reference=100*model["reference"][d],evidence=[]))
    result.update(profile_id=pid,profile_name=names.get(pid),description=DESCRIPTIONS.get(pid),
                  status="complete" if pid else "partial",assessment_id=str(uuid4()),recorded=False,
                  recommendations=actions,direct=direct,model_version=model["version"],
                  disclaimer="Support options are voluntary. These results do not determine loan eligibility or approval.")
    return dict(version=body.version,profile=result,assistance=support)
