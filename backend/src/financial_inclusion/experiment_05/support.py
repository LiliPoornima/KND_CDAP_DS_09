"""Portable one-hot logistic inference, grouped to original survey fields."""
from math import exp
import pandas as pd

from .features import encode,enough,fields


def estimate(row,artifact):
    parts = {}
    for key in artifact["keys"]:
        effect = artifact["effects"][key]
        parts[key] = effect["codes"].get(str(int(row[key])),0.)-effect["mean"]
    logit = artifact["base"] + sum(parts.values())
    return 1/(1+exp(-logit)), dict(scale="log odds of reporting help",base=artifact["base"],
                                   output=logit,contributions=parts)


def assistance(answers,account_fin,reported,artifact):
    x = encode(pd.DataFrame([answers],index=[0]))
    keys = artifact["keys"] if artifact else []
    eligible = None if account_fin is None else account_fin==0
    sufficient = bool(artifact) and bool(enough(x,keys).iloc[0]) and all(
        str(x.at[0,k]) in artifact["effects"][k]["codes"] for k in keys)
    result = dict(eligible=eligible,sufficient=sufficient,reported=reported,prediction=None,
                  probability=None,shap=None,status="abstained",options=[])
    if not eligible:
        result.update(status="ineligible" if eligible is False else "unknown",
                      reason="Already has a financial institution account." if eligible is False
                      else "Confirm financial institution account ownership.")
        return result
    guided = "Offer guided account opening at a branch. Ask which steps the applicant wants help with."
    ask = "Ask privately whether guidance would be useful and offer a choice of assisted or independent service."
    result["options"] = [ask]
    if reported in (1,2):
        result.update(status="reported",reason="Applicant reports needing help opening an account."
                      if reported==2 else "Applicant reports being able to use an account independently.",
                      options=[guided] if reported==2 else ["Offer self-service information and help on request."])
    elif reported==4:
        result["reason"] = "Response declined. No inference made."
    elif not artifact:
        result["reason"] = "Assistance model unavailable. Ask directly."
    elif not sufficient:
        result["reason"] = "Insufficient supported answers for assistance estimation."
    elif not artifact["enabled"] or int(x.at[0,"con1"]) not in artifact["supported_phone_codes"]:
        result["reason"] = "Development validation was too weak for this group. Ask directly."
    else:
        p,explanation = estimate(x.iloc[0],artifact)
        if abs(p-.5)<artifact["width"]:
            result["reason"] = "Estimate falls in the uncertainty interval. Ask directly."
        else:
            result.update(status="predicted",prediction=int(p>=.5),probability=p,shap=explanation,
                          reason="Possible need for account-opening help." if p>=.5 else
                          "Independent use appears more likely. Confirm the applicant’s preference.",
                          options=[guided] if p>=.5 else [ask])
    return result
