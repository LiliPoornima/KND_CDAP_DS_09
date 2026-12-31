"""Apply a frozen Experiment 04 release without fitting a model."""
import numpy as np
import pandas as pd

from .contract import fields, U
from .scores import DIMS, ITEMS, gaps, score, top_two


def assign(scores, model):
    if model["dimensions"] != DIMS:
        raise ValueError("Incompatible dimension order")
    centers = np.array([p["center"] for p in model["profiles"]])
    x = scores[DIMS].to_numpy(float)
    if not np.all((x >= 0) & (x <= 1)):
        raise ValueError("Complete scores required")
    nearest = ((x[:, None, :] - centers)**2).sum(axis=2).argmin(axis=1)
    return [model["profiles"][i]["id"] for i in nearest]


def assess(answers, model, nonresponse=None):
    """Accept integer form responses and nulls. Report available dimensions in points."""
    if set(answers) - fields.keys() or any(type(x) is not int and x is not None for x in answers.values()):
        raise ValueError("Expected known field names with integer codes or null")
    scores, indicators, status = score(pd.DataFrame([answers], index=[0]))
    for key, reason in (nonresponse or {}).items():
        if (key not in fields or reason not in ("unknown", "refused")
                or status.at[0, key] not in ("missing", "unknown_or_refused", reason)):
            raise ValueError("Nonresponse metadata conflicts with the answer or routing")
        status.at[0, key] = reason
    complete = bool(scores.notna().all(axis=None))
    delta = gaps(scores, model["reference"]).iloc[0]
    ranked = top_two(delta)
    details = {}
    for dim in DIMS:
        if pd.isna(delta[dim]):
            continue
        evidence = []
        for key in ITEMS[dim]:
            value = indicators.at[0, key]
            contribution = "excluded" if pd.isna(value) else f"{100*value:.1f}/100"
            spec = fields[key]
            if status.at[0, key] == "structural_zero":
                key = next(iter(spec["structural_zero_if"]))
                spec = fields[key]
            label = spec["options"][answers[key]][0]
            evidence.append(f"{spec['definition']} — {label} ({contribution})")
        details[dim] = dict(points=100*scores.at[0, dim], gap=100*delta[dim],
                            reference=100*model["reference"][dim],
                            evidence=list(dict.fromkeys(evidence)))
    return dict(profile=assign(scores, model)[0] if complete else None, partial=not complete,
                dimensions=details, states=status.iloc[0].to_dict(), top_gaps=ranked,
                applicable=int(indicators.at[0, "usage_applicable_count"]) if U in details else None,
                summary="Below the development mean in " + ", ".join(ranked) if ranked else
                "No below-reference gap identified in available dimensions." if details else
                "No complete dimensions.")
