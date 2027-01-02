"""Freeze the portable logistic model and subgroup safeguards before holdout evaluation."""
import hashlib
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .train import DATA,OUT,load,metrics
from backend.src.financial_inclusion.experiment_05.support import estimate


def export(d,cfg,pipe):
    keys = cfg["keys"]
    oof = pd.read_csv(DATA/"oof.csv",index_col=0).loc[d.index,"rich_logistic"]
    validation = []
    for phone,g in d.groupby("con1"):
        validation.append(dict(phone=int(phone),**metrics(g.target,oof.loc[g.index])))
    pd.DataFrame(validation).to_csv(OUT/"phone_cv.csv",index=False)
    cfg["supported_phone_codes"] = [v["phone"] for v in validation if v["balanced"]>=.55]
    encoder,lr = pipe.steps[0][1],pipe.steps[1][1]
    z = encoder.transform(d[keys])
    cfg["base"] = float(lr.intercept_[0]+z.mean(0)@lr.coef_[0])
    cfg["effects"] = {}
    offset = 0
    for k,codes in zip(keys,encoder.categories_):
        end = offset+len(codes)
        coefs = lr.coef_[0,offset:end]
        cfg["effects"][k] = dict(codes=dict(zip(map(str,codes),coefs)),mean=z[:,offset:end].mean(0)@coefs)
        offset = end
    cfg["version"] = "05.1"
    (OUT/"assistance.json").write_text(json.dumps(cfg,indent=2))
    return cfg


def calibration(y,p,name):
    frame = pd.DataFrame(dict(y=y,p=p))
    bins = frame.groupby(pd.cut(p,np.linspace(0,1,11),include_lowest=True),observed=True)
    table = bins.agg(n=("p","size"),estimate=("p","mean"),observed=("y","mean"))
    table.to_csv(OUT/f"{name}_calibration.csv")
    return (table.n*(table.estimate-table.observed).abs()).sum()/len(p)


def main():
    df,fold = load()
    cfg = json.loads((OUT/"selection.json").read_bytes())
    path = DATA/"classifier.joblib"
    assert cfg["name"]=="logistic" and len(cfg["keys"])==11
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg["model_sha256"]
    pipe = joblib.load(path)
    d = df[fold>=0]
    cfg = export(d,cfg,pipe)
    oof = pd.read_csv(DATA/"oof.csv",index_col=0).rich_logistic
    cv_ece = calibration(d.target,oof,"development")
    t = df[fold<0]
    keys = cfg["keys"]
    p = pd.Series(pipe.predict_proba(t[keys])[:,1],index=t.index)
    test_ece = calibration(t.target,p,"test")
    keep = (abs(p-.5)>=cfg["width"]) & t.con1.isin(cfg["supported_phone_codes"]) & cfg["enabled"]
    metrics_table = [dict(group="prior",**metrics(t.target,np.full(len(t),d.target.mean()))),
                     dict(group="all",**metrics(t.target,p)),
                     dict(group="issued",**metrics(t.target[keep],p[keep]))]
    print(pd.DataFrame(metrics_table).to_string(index=False))
    pd.DataFrame(metrics_table).to_csv(OUT/"test_metrics.csv",index=False)
    meta = pd.read_csv(DATA/"metadata.csv",index_col=0).loc[t.index].drop(columns="wgt")
    meta["age"] = pd.cut(meta.age,[-1,24,34,44,54,64,200])
    meta["phone"] = t.con1
    groups = []
    for key in meta:
        for label,idx in meta.groupby(key,observed=True).groups.items():
            if len(idx)>=30:
                groups.append(dict(field=key,group=label,issued=keep.loc[idx].mean(),
                                   **metrics(t.target.loc[idx],p.loc[idx])))
    pd.DataFrame(groups).to_csv(OUT/"subgroups.csv",index=False)
    enc,lr = pipe.steps[0][1],pipe.steps[1][1]
    z = enc.transform(t[keys])
    dev = enc.transform(d[keys])
    offsets = np.cumsum([0]+[len(c) for c in enc.categories_])[:-1]
    rankings = []
    for seed in [0,42,43,44,45,46]:
        bg = dev if not seed else dev[np.random.default_rng(seed).choice(len(dev),500,replace=False)]
        values = shap.LinearExplainer(lr,bg.mean(0,keepdims=True))(z)
        grouped = np.add.reduceat(values.values,offsets,axis=1)
        error = abs(values.base_values+grouped.sum(1)-pipe.decision_function(t[keys])).max()
        assert error<1e-9
        importance = pd.Series(abs(grouped).mean(0),index=keys).sort_values(ascending=False)
        top = list(importance.index[:3])
        if seed==0:
            first = top
            importance.to_csv(OUT/"assistance_importance.csv")
            importance.sort_values().plot.barh(color="#157a78",figsize=(8,5))
            plt.xlabel("Mean absolute SHAP contribution (log odds)")
            plt.tight_layout()
            plt.savefig(OUT/"assistance.png",dpi=150)
            plt.close()
            local = [estimate(row,cfg) for row in t[keys].to_dict("records")]
            np.testing.assert_allclose([q for q,_ in local],p,atol=1e-10)
            np.testing.assert_allclose([list(e["contributions"].values()) for _,e in local],grouped,atol=1e-10)
            r = np.where(keep)[0][0]
            shap.plots.waterfall(shap.Explanation(grouped[r],base_values=cfg["base"],
                                 data=t.iloc[r][keys].values,feature_names=keys),show=False)
            plt.title("Reported assistance | log odds")
            plt.savefig(OUT/"local_help.png",dpi=150,bbox_inches="tight")
            plt.close()
        rankings.append(dict(seed=seed,ranking=" ".join(top),overlap=len(set(first)&set(top))/3,error=error))
    pd.DataFrame(rankings).to_csv(OUT/"stability.csv",index=False)
    print("ECE",cv_ece,test_ece,"top",first)
    (OUT/"calibration.json").write_text(json.dumps(dict(development=cv_ece,test=test_ece,shap=shap.__version__)))


if __name__=="__main__":
    main()
