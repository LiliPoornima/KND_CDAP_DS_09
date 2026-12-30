"""Five-fold selection. This module scores no test records."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, auc,
    precision_recall_curve)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from backend.src.financial_inclusion.experiment_05.direct import DATA,OUT
from backend.src.financial_inclusion.experiment_05.features import SHORT,RICH


def metrics(y,p):
    pred = p>=.5
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    result = dict(n=len(y),rate=y.mean(),mean_prediction=p.mean(),accuracy=accuracy_score(y,pred),
                  brier=brier_score_loss(y,p),tn=tn,fp=fp,fn=fn,tp=tp,
                  precision=precision_score(y,pred,zero_division=0),
                  recall=recall_score(y,pred,zero_division=0))
    if len(np.unique(y))==2:
        precision,recall,_ = precision_recall_curve(y,p)
        result.update(balanced=balanced_accuracy_score(y,pred),macro_f1=f1_score(y,pred,average="macro"),
                      roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),
                      pr_auc=auc(recall,precision))
    return result


def candidates():
    return dict(prior=DummyClassifier(strategy="prior"),
                logistic=LogisticRegression(max_iter=1000,C=.5),
                forest=RandomForestClassifier(n_estimators=150,min_samples_leaf=35,random_state=42),
                boosting=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=8,learning_rate=.06,random_state=42),
                mlp=MLPClassifier((32,16),early_stopping=True,random_state=42,max_iter=150))


def load():
    cohort = json.loads((OUT/"cohort.json").read_bytes())
    assert hashlib.sha256((DATA/"manifest.csv").read_bytes()).hexdigest()==cohort["manifest"]
    manifest = pd.read_csv(DATA/"manifest.csv",index_col=0)
    df = pd.read_csv(DATA/"assistance.csv",index_col=0)
    assert manifest.index.equals(df.index) and df.index.is_unique
    assert (manifest.fold.eq(-1)==manifest.split.eq("test")).all()
    return df,manifest.fold


@threadpool_limits.wrap(limits=1)
def main():
    df,fold = load()
    d = df[fold>=0]
    y = d.target
    results,rows = [],[]
    predictions = pd.DataFrame(index=d.index)
    for size,keys in [("short",SHORT),("rich",RICH)]:
        for name,clf in candidates().items():
            model = make_pipeline(OneHotEncoder(handle_unknown="ignore",sparse_output=False),clf)
            p = pd.Series(index=d.index,dtype=float)
            for i in range(5):
                val = fold.loc[d.index]==i
                model.fit(d.loc[~val,keys],y[~val])
                p[val] = model.predict_proba(d.loc[val,keys])[:,1]
                rows.append(dict(size=size,model=name,fold=i,**metrics(y[val],p[val])))
            results.append(dict(size=size,model=name,**metrics(y,p)))
            predictions[size+"_"+name] = p
    predictions.to_csv(DATA/"oof.csv")
    pd.DataFrame(rows).to_csv(OUT/"folds.csv",index=False)
    summary = pd.DataFrame(results)
    summary.to_csv(OUT/"cv.csv",index=False)
    print(summary[["size","model","balanced","roc_auc","brier"]].to_string(index=False))
    # Prefer a transparent model within 0.003 Brier of the best non-dummy.
    real = summary[summary.model!="prior"]
    best = real.loc[real.brier.idxmin()]
    linear = real[real.model=="logistic"].sort_values("brier").iloc[0]
    pick = linear if linear.brier<=best.brier+.003 else best
    keys = RICH if pick["size"]=="rich" else SHORT
    model = make_pipeline(OneHotEncoder(handle_unknown="ignore",sparse_output=False),candidates()[pick.model])
    model.fit(d[keys],y)
    path = DATA/"classifier.joblib"
    joblib.dump(model,path,compress=3)
    p = predictions[pick["size"]+"_"+pick.model]
    policies = []
    for width in [0,.05,.1,.15,.2,.25]:
        keep = abs(p-.5)>=width
        if keep.any():
            policies.append(dict(width=width,coverage=keep.mean(),**metrics(y[keep],p[keep])))
    policies = pd.DataFrame(policies)
    policies.to_csv(OUT/"policies.csv",index=False)
    viable = policies[(policies.coverage>=.3)&(policies.balanced>=.65)]
    enabled = bool(pick.roc_auc>=.60 and pick.brier<summary.iloc[0].brier-.005 and len(viable))
    cfg = dict(name=pick.model,keys=keys,enabled=enabled,seed=42,sklearn=sklearn.__version__,
               width=float(viable.iloc[0].width) if enabled else .5,
               model_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(cfg)
    (OUT/"selection.json").write_text(json.dumps(cfg,indent=2))


if __name__=="__main__":
    main()
