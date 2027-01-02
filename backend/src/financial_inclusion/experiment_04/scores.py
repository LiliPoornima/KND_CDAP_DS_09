"""Shared survey and officer-form scoring. All internal scales are fractions."""
import pandas as pd

from .contract import fields, states, C, A, U, S, R

DIMS = [C, A, U, S, R]
ITEMS = {d: [k for k, f in fields.items() if f["dimension"] == d and f["role"] == "indicator"]
         for d in DIMS}


def score(frame):
    raw = frame.reindex(columns=list(fields))
    reasons = states(raw)
    values = pd.DataFrame(index=raw.index)
    scores = pd.DataFrame(index=raw.index)
    for dim, keys in ITEMS.items():
        for key in keys:
            mapping = {code: option[2] for code, option in fields[key]["options"].items()}
            v = raw[key].map(mapping).where(reasons[key].eq("valid"))
            values[key] = v.mask(reasons[key].eq("structural_zero"), 0.)
        allowed = reasons[keys].isin(["valid", "structural_zero", "not_applicable"]).all(axis=1)
        scores[dim] = values[keys].mean(axis=1).where(allowed)
    values["usage_applicable_count"] = values[ITEMS[U]].count(axis=1).where(scores[U].notna())
    return scores, values, reasons


def gaps(scores, reference):
    return scores.rsub(pd.Series(reference), axis="columns").clip(lower=0)[DIMS]


def top_two(row):
    return sorted((d for d in DIMS if row[d] > 0), key=lambda d: -row[d])[:2]
