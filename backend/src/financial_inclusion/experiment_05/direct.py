"""Frozen 04.2 Voronoi profiles with exact fixed-pair interventional SHAP."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..experiment_04.scores import DIMS, ITEMS
from ..experiment_04.contract import fields

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT/"outputs/financial_inclusion/experiment_05"
OLD = ROOT/"outputs/financial_inclusion/experiment_04"
DATA = ROOT/"data/financial_inclusion/experiment_05"
DEV = DATA.parent/"experiment_04"
MODEL = OLD/"batch02/model.json"
FORM = ROOT/"frontend/financial_inclusion/experiment_04/questions.json"


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


@lru_cache
def frozen():
    cfg = json.loads((OUT/"profile.json").read_bytes())
    model = json.loads(MODEL.read_bytes())
    if (model["version"] != "04.2" or model["dimensions"] != DIMS or model["indicators"] != ITEMS
            or digest(MODEL) != cfg["model"] or digest(FORM) != cfg["form"]
            or json.loads(FORM.read_bytes())["fields"] != json.loads(json.dumps(fields))):
        raise ValueError("Frozen profile release mismatch")
    return model, cfg


def pairwise(x, centers, mean):
    distances = ((x[:,None,:]-centers)**2).sum(axis=2)
    a,b = np.argsort(distances, axis=1, kind="stable")[:,:2].T
    w = 2*(centers[a]-centers[b])
    bias = (centers[b]**2-centers[a]**2).sum(1)
    base = bias + (w*mean).sum(1)
    phi = w*(x-mean)
    margin = distances[np.arange(len(x)),b]-distances[np.arange(len(x)),a]
    return a,b,distances,margin,base,phi


def explain(scores, model, cfg):
    profiles = model["profiles"]
    x = np.array([[scores[d] for d in DIMS]])
    if not np.all((x>=0)&(x<=1)):
        raise ValueError("Incomplete dimensions")
    a,b,dist,m,base,phi = pairwise(x,np.array([p["center"] for p in profiles]),np.array(cfg["mean"]))
    return dict(assigned=profiles[a[0]]["id"], alternative=profiles[b[0]]["id"],
                alternative_name=profiles[b[0]]["name"], margin=m.item(), base=base.item(),
                scale="squared distance difference", close=bool(m[0]<=cfg["boundary"]),
                threshold=cfg["boundary"], distances={p["id"]:float(np.sqrt(d)) for p,d in zip(profiles,dist[0])},
                contributions=dict(zip(DIMS,phi[0].tolist())),
                ranking=[DIMS[i] for i in np.argsort(-abs(phi[0]),kind="stable")])
