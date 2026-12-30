"""Holdout fidelity to frozen development profiles, with descriptive subgroup audits."""
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

from .supervised import (DATA, DIMS, ID, LOCAL, REPORT, TEACHER, assign, digest, metrics,
                         score, teacher)
from .foundation import RAW


def load_model(config, name):
    path = LOCAL/f"{name}.joblib"
    if digest(path) != config["files"][name] or digest(TEACHER) != config["teacher"]:
        raise ValueError("Frozen artifact mismatch")
    model = joblib.load(path)
    assert list(model.classes_) == list(range(len(config["classes"])))
    assert list(model.feature_names_in_) == config["features"] == DIMS
    return model


def interval(success, n):
    return binomtest(int(success), int(n)).proportion_ci(method="wilson")


def subgroups(test, scores, predictions, selected):
    keys = ["economycode","regionwb","female","age","inc_q","educ","emp_in","urbanicity"]
    meta = pd.read_csv(RAW, usecols=[ID]+keys, index_col=ID)
    meta["age"] = pd.cut(meta.age, [-1,24,34,44,54,64,200])
    eligible = pd.read_csv(DATA/"split_manifest.csv", index_col=ID).index
    rows, shares = [], []
    for key in keys:
        for label, ids in meta.groupby(meta[key].astype("string").fillna("missing")).groups.items():
            idx = test.index.intersection(ids)
            n = len(idx)
            if n < 30:
                continue
            retained = len(eligible.intersection(ids))
            p = predictions.loc[idx]
            hits = p.teacher.eq(p[selected]).sum()
            lo, hi = interval(hits, n)
            rl, rh = interval(retained, len(ids))
            rows.append(dict(attribute=key, group=label, raw=len(ids), eligible=retained,
                             retention=retained/len(ids), retention_low=rl, retention_high=rh,
                             test=n, agreement=hits/n, low=lo, high=hi,
                             **scores.loc[idx].mean(), **scores.loc[idx].std().add_suffix("_sd")))
            for profile, size in p.teacher.value_counts().items():
                if min(size,n-size) >= 10:
                    low, high = interval(size,n)
                    shares.append(dict(attribute=key, group=label, profile=profile,
                                       count=size, test=n, share=size/n, low=low, high=high))
    pd.DataFrame(rows).to_csv(REPORT/"subgroups.csv", index=False)
    pd.DataFrame(shares).to_csv(REPORT/"prevalence.csv", index=False)


@threadpool_limits.wrap(limits=1)
def main():
    cfg = json.loads((REPORT/"selection.json").read_bytes())
    classes = np.array(cfg["classes"])
    frozen = teacher()
    test = pd.read_csv(DATA/"test.csv", index_col=ID)
    manifest = pd.read_csv(DATA/"split_manifest.csv", index_col=ID)
    assert test.index.equals(manifest.index[manifest.split.eq("test")])
    assert test.index.is_unique and len(test)==8525
    assert test.index.intersection(pd.read_csv(LOCAL/"folds.csv",index_col=ID).index).empty
    x = score(test)[0]
    p = pd.DataFrame({"teacher":assign(x, frozen)}, index=x.index)
    rows, details = [], []
    for name in cfg["files"]:
        model = load_model(cfg, name)
        start = perf_counter()
        pred = classes[model.predict(x)]
        elapsed = perf_counter()-start
        p[name] = pred
        hits = int(p.teacher.eq(pred).sum())
        low, high = interval(hits,len(x))
        rows.append(dict(model=name, **metrics(p.teacher,pred), errors=len(x)-hits, low=low,
                         high=high, predict_ms=elapsed*1000))
        report = classification_report(p.teacher,pred,labels=classes,output_dict=True)
        details.extend(dict(model=name, profile=k, **report[k]) for k in classes)
        pd.DataFrame(confusion_matrix(p.teacher,pred,labels=classes), index=classes,
                     columns=classes).to_csv(REPORT/f"confusion_{name}.csv")
    p.to_csv(LOCAL/"predictions.csv")
    x.to_csv(LOCAL/"test_scores.csv")
    pd.DataFrame(details).to_csv(REPORT/"per_class.csv", index=False)
    pd.DataFrame(rows).to_csv(REPORT/"holdout.csv", index=False)
    subgroups(test,x,p,cfg["selected"])


if __name__ == "__main__":
    main()
