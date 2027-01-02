"""Fit supervised surrogates only on the development partition."""
import hashlib
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .foundation import DATA, OUT, ID, FORM
from backend.src.financial_inclusion.experiment_04.profiles import assign
from backend.src.financial_inclusion.experiment_04.scores import DIMS, score

REPORT = OUT/"batch03"
LOCAL = DATA/"batch03"
TEACHER = OUT/"batch02/model.json"
SEED = 42


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def teacher():
    model = json.loads(TEACHER.read_bytes())
    if model["form_sha256"] != digest(FORM/"questions.json"):
        raise ValueError("Form changed since profile discovery")
    return model


def development():
    frame = pd.read_csv(DATA/"development.csv", index_col=ID)
    x = score(frame)[0]
    y = pd.read_csv(DATA/"development_labels.csv", index_col=ID).profile
    assert x.index.is_unique and x.index.equals(y.index) and len(x) == 50000
    assert assign(x, teacher()) == y.tolist()
    return x, y


def candidates(seed=SEED):
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(
            C=100, max_iter=2000, tol=1e-9, random_state=seed)),
        "forest": RandomForestClassifier(n_estimators=120, random_state=seed, n_jobs=1),
        "boosting": HistGradientBoostingClassifier(max_iter=120, random_state=seed),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(32,16), early_stopping=True, max_iter=250, random_state=seed))
    }


def metrics(y, pred):
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro"))


@threadpool_limits.wrap(limits=1)
def main():
    for folder in (REPORT, LOCAL):
        folder.mkdir(exist_ok=True, parents=True)
    x, y = development()
    classes = sorted(y.unique())
    y = y.map({label: i for i, label in enumerate(classes)})
    folds = pd.DataFrame(index=x.index)
    rows = []
    for i, (train, val) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x,y)):
        folds.loc[x.index[val], "fold"] = i
        for name, model in candidates().items():
            start = perf_counter()
            model.fit(x.iloc[train], y.iloc[train])
            fitted = perf_counter()
            pred = model.predict(x.iloc[val])
            elapsed = perf_counter()-fitted
            folds.loc[x.index[val], name] = pred
            rows.append(dict(model=name, fold=i, fit_s=fitted-start, predict_s=elapsed,
                             **metrics(y.iloc[val], pred)))
        print("Completed fold", i+1, flush=True)
    folds.to_csv(LOCAL/"folds.csv")
    results = pd.DataFrame(rows)
    results.to_csv(REPORT/"fold_metrics.csv", index=False)
    summary = results.drop(columns="fold").groupby("model").agg(["mean","std"])
    summary.to_csv(REPORT/"cv.csv")
    means = summary["macro_f1"]["mean"]
    # Prefer the interpretable linear boundary within 0.001 absolute macro-F1.
    selected = "logistic" if means.max()-means.logistic <= .001 else means.idxmax()
    files = {}
    for name, estimator in candidates().items():
        path = LOCAL/f"{name}.joblib"
        joblib.dump(estimator.fit(x, y), path, compress=3)
        files[name] = digest(path)
    freeze = dict(version="04.3", selected=selected, seed=SEED, features=DIMS,
                  classes=classes, teacher=digest(TEACHER), files=files,
                  sklearn=sklearn.__version__, min_macro_f1=.90, min_recall=.80,
                  max_cv_drop=.01, min_top3_overlap=2/3, max_additivity_error=1e-6)
    (REPORT/"selection.json").write_text(json.dumps(freeze, indent=2))
    print(means, selected)


if __name__ == "__main__":
    main()
