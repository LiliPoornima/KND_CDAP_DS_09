"""Exact centroid evidence and optional independent linear SHAP in class-logit units."""
import numpy as np

from .profiles import assess
from .scores import DIMS


def evidence(scores, teacher, surrogate=None):
    x = np.array([scores[d] for d in DIMS], dtype=float)
    if not np.all((0 <= x) & (x <= 1)):
        raise ValueError("Complete scores required")
    ids = [p["id"] for p in teacher["profiles"]]
    centers = np.array([p["center"] for p in teacher["profiles"]])
    squared = ((x-centers)**2).sum(axis=1)
    first, second = np.argsort(squared, kind="stable")[:2]
    delta = x-centers[first]
    result = dict(profile=ids[first], distance=float(np.sqrt(squared[first])),
                  runner_up=ids[second], next_distance=float(np.sqrt(squared[second])),
                  signed_difference=dict(zip(DIMS, delta.tolist())),
                  squared_distance=dict(zip(DIMS, (delta**2).tolist())),
                  shap=None, status="unavailable")
    if not surrogate or not surrogate.get("passed"):
        return result
    try:
        if (surrogate["features"] != DIMS or surrogate["classes"] != ids
                or surrogate["profiles"] != teacher["profiles"]):
            return result
        weights = np.asarray(surrogate["weights"], float)
        baseline = np.asarray(surrogate["background_mean"], float)
        intercept = np.asarray(surrogate["intercept"], float)
        if weights.shape != centers.shape or baseline.shape != x.shape or intercept.shape != squared.shape:
            return result
        logits = weights @ x + intercept
        base = weights @ baseline + intercept
        phi = weights * (x-baseline)
        if not np.isfinite([logits,base]).all() or not np.allclose(base+phi.sum(1), logits):
            return result
    except (TypeError, ValueError, KeyError):
        return result
    if logits.argmax() != first:
        result["status"] = "disagreement"
        return result
    values = phi[first]
    top = np.argsort(-abs(values), kind="stable")[:3]
    result.update(status="explained", shap=dict(
        scale="raw class logit", base=float(base[first]), output=float(logits[first]),
        contributions=dict(zip(DIMS, values.tolist())),
        top=[dict(dimension=DIMS[i], score=float(x[i]), contribution=float(values[i]),
                  direction="raises" if values[i] > 0 else "lowers") for i in top if values[i] != 0]))
    return result


def explain_assessment(answers, teacher, surrogate=None, nonresponse=None):
    result = assess(answers, teacher, nonresponse)
    result["evidence"] = None
    if not result["partial"]:
        x = {d: result["dimensions"][d]["points"]/100 for d in DIMS}
        result["evidence"] = evidence(x, teacher, surrogate)
    return result
