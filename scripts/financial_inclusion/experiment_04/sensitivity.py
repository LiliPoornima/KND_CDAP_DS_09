"""Stress-test mappings and the multi-start K-Means baseline."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .compare import REPORT, sample
from .foundation import DATA, RAW, ID
from backend.src.financial_inclusion.experiment_04.scores import score, A, C, R, U


@threadpool_limits.wrap(limits=1)
def main():
    df = pd.read_csv(DATA/"development.csv")
    scores, v, _ = score(df)
    composite = pd.read_csv(RAW, usecols=[ID, "anydigpayment"]).set_index(ID).loc[df[ID]]
    assert composite.anydigpayment.isin([0, 1]).all()
    freq = df.con12.map({1:1, 2:.5, 3:.25, 4:.1, 7:0})
    ease = v.fin24a.map({0:0, .25:1/3, .5:2/3, 1:1})
    variants = {
        "account only": scores.assign(**{A: df.account}),
        "any digital payment": scores.assign(**{U: composite.anydigpayment.to_numpy()}),
        "ordinal": scores.assign(**{C:(v.internet_use+v.con9+freq)/3, R:(v.saved+ease+v.fin24b)/3}),
        "merchant half": scores.assign(**{U:(scores[U]+v.merchantpay_dig)/2}),
        "standardized": StandardScaler().fit_transform(scores),
    }
    candidates = json.loads((REPORT/"centers.json").read_text())
    results, runs = [], []
    for k in [4, 5]:
        centers = np.array(candidates[f"KMeans_{k}"])
        baseline = cdist(scores, centers).argmin(1)
        for name, frame in variants.items():
            x = np.asarray(frame)
            assert np.isfinite(x).all()
            labels = KMeans(k, n_init=30, random_state=42).fit_predict(x)
            counts = pd.crosstab(baseline, labels).to_numpy()
            matches = linear_sum_assignment(-counts)
            results.append(dict(k=k, variant=name, ARI=adjusted_rand_score(baseline, labels),
                                changed=1-counts[matches].sum()/len(df)))
        for mode in ["seed", "subsample"]:
            for seed in range(20):
                train = scores if mode == "seed" else scores.iloc[sample(df, 40000, seed)]
                model = KMeans(k, n_init=30, random_state=seed).fit(train)
                cost = cdist(centers, model.cluster_centers_)
                runs.append(dict(k=k, mode=mode, seed=seed,
                                 ARI=adjusted_rand_score(baseline, model.predict(scores)),
                                 drift=cost[linear_sum_assignment(cost)].mean()))
        pd.DataFrame(results).to_csv(REPORT/"sensitivity.csv", index=False)
        pd.DataFrame(runs).to_csv(REPORT/"multistart.csv", index=False)


if __name__ == "__main__":
    main()
