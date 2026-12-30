"""Validate SHAP against the fitted multinomial decision function and export portable parameters."""
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import StratifiedShuffleSplit

from .evaluate import load_model
from .supervised import REPORT, LOCAL, ID, DIMS, development, teacher
from backend.src.financial_inclusion.experiment_04.explain import evidence


def sample(y, size, seed):
    idx = next(StratifiedShuffleSplit(1, train_size=size, random_state=seed).split(y,y))[0]
    return y.index[idx]


def figures(x, values, classes):
    names = ["Connectivity","Access","Usage","Safety","Resilience"]
    importance = pd.DataFrame(abs(values).mean(axis=0), index=DIMS, columns=classes)
    importance.to_csv(REPORT/"importance.csv")
    ax = importance.rename(index=dict(zip(DIMS,names))).plot.barh(
        figsize=(9,5), color=["#144660","#178574","#ce632d","#8859a7"])
    ax.set_xlabel("Mean absolute SHAP contribution (raw class logit)")
    ax.set_title("Profile prediction  /  1,000 stratified holdout respondents")
    ax.figure.tight_layout()
    ax.figure.savefig(REPORT/"importance.png", dpi=160)
    plt.close("all")
    np.random.seed(42)
    for i, name in enumerate(classes):
        explanation = shap.Explanation(values=values[:,:,i], data=x.to_numpy(), feature_names=names)
        shap.plots.beeswarm(explanation, show=False, plot_size=(9,4.5))
        plt.xlabel("SHAP contribution to raw class logit")
        plt.title(name)
        plt.savefig(REPORT/f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close("all")


def main():
    cfg = json.loads((REPORT/"selection.json").read_bytes())
    if cfg["selected"] != "logistic":
        raise ValueError("Review explainer for changed selection")
    pipe = load_model(cfg,"logistic")
    scaler, linear = pipe.steps[0][1], pipe.steps[1][1]
    weights = linear.coef_/scaler.scale_
    intercept = linear.intercept_ - weights @ scaler.mean_
    classes = cfg["classes"]
    dev, y = development()
    test = pd.read_csv(LOCAL/"test_scores.csv", index_col=ID)
    pred = pd.read_csv(LOCAL/"predictions.csv", index_col=ID)
    assert test.index.equals(pred.index) and dev.index.intersection(test.index).empty
    x = test.loc[sample(pred.teacher,1000,42)]
    z = scaler.transform(x)
    outputs = pipe.decision_function(x)
    backgrounds, runs = {}, []
    for seed in range(42,47):
        ids = sample(y,100,seed)
        backgrounds[seed] = ids
        bg = dev.loc[ids]
        explainer = shap.LinearExplainer(linear, shap.maskers.Independent(scaler.transform(bg)))
        start = perf_counter()
        explanation = explainer(z)
        ms = (perf_counter()-start)*1000
        phi = explanation.values
        assert phi.shape == (len(x),len(DIMS),len(classes))
        err = abs(explanation.base_values+phi.sum(1)-outputs).max()
        expected = (x.to_numpy()-bg.mean().to_numpy())[:,:,None]*weights.T
        np.testing.assert_allclose(phi,expected,atol=1e-9)
        ranks = np.argsort(-abs(phi).mean(0),axis=0)[:3].T
        if seed == 42:
            reference, values, mean = ranks, phi, bg.mean().to_numpy()
        for k, label in enumerate(classes):
            runs.append(dict(seed=seed, profile=label, max_error=err, batch_ms=ms,
                             overlap=len(set(reference[k]) & set(ranks[k]))/3,
                             ranking=" | ".join(DIMS[i] for i in ranks[k])))
    pd.DataFrame(backgrounds).to_csv(LOCAL/"backgrounds.csv", index=False)
    np.savez_compressed(LOCAL/"shap.npz", ids=x.index.to_numpy(), values=values,
                        features=DIMS, classes=classes, base=weights@mean+intercept)
    checks = pd.DataFrame(runs)
    checks.to_csv(REPORT/"shap_checks.csv", index=False)
    result = pd.read_csv(REPORT/"holdout.csv", index_col=0).loc["logistic"]
    recall = pd.read_csv(REPORT/"per_class.csv").query("model == 'logistic'").recall.min()
    cv = pd.read_csv(REPORT/"fold_metrics.csv").query("model == 'logistic'").macro_f1.mean()
    passed = bool(result.macro_f1 >= max(cfg["min_macro_f1"],cv-cfg["max_cv_drop"])
                  and recall >= cfg["min_recall"] and checks.max_error.max() <= cfg["max_additivity_error"]
                  and checks.overlap.min() >= cfg["min_top3_overlap"])
    frozen = teacher()
    artifact = dict(features=DIMS, classes=classes, profiles=frozen["profiles"],
                    weights=weights.tolist(), intercept=intercept.tolist(), background_mean=mean.tolist(),
                    passed=passed, shap_version=shap.__version__, scale="raw class logit",
                    teacher=cfg["teacher"], model=cfg["files"]["logistic"])
    if passed:
        records = test.to_dict("records")
        start = perf_counter()
        local = [evidence(row,frozen,artifact) for row in records]
        artifact["mean_local_ms"] = (perf_counter()-start)*1000/len(records)
        assert [r["profile"] for r in local] == pred.teacher.tolist()
        ok = pred.teacher.eq(pred.logistic)
        assert [r["status"] == "explained" for r in local] == ok.tolist()
        assert [r["status"] == "disagreement" for r in local] == (~ok).tolist()
        logits = pipe.decision_function(test)
        np.testing.assert_allclose([r["shap"]["output"] for r in local if r["shap"]],
                                   logits[ok].max(1),atol=1e-9)
    (REPORT/"linear_shap.json").write_text(json.dumps(artifact,indent=2))
    figures(x,values,classes)
    print("Gate",passed,"Max error",checks.max_error.max(),"Min overlap",checks.overlap.min())


if __name__ == "__main__":
    main()
