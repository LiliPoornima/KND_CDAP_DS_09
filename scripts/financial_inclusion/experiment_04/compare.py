"""Development-only discovery, using one shared evaluation subset."""
import json

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, adjusted_rand_score, davies_bouldin_score,
                             calinski_harabasz_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedShuffleSplit
from threadpoolctl import threadpool_limits

from .foundation import DATA, OUT, GEO, ID
from backend.src.financial_inclusion.experiment_04.scores import score, DIMS

REPORT = OUT/"batch02"
KS = range(2, 7)


def sample(df, n, seed):
    return next(StratifiedShuffleSplit(1, train_size=n, random_state=seed).split(df, df[GEO]))[0]


def fit(x, train, method, seed, starts):
    z = x[train]
    if method == "Ward":
        tree = linkage(z, method="ward")
        cuts = cut_tree(tree, n_clusters=list(KS))
    for k in KS:
        extra = {}
        if method == "Ward":
            centers = np.array([z[cuts[:, k-2] == j].mean(0) for j in range(k)])
            labels = cdist(x, centers).argmin(1)
            labels[train] = cuts[:, k-2]
        elif method == "GMM":
            model = GaussianMixture(k, covariance_type="diag", reg_covar=.001,
                                    n_init=min(starts, 3), random_state=seed).fit(z)
            centers, labels = model.means_, model.predict(x)
            extra = dict(bic=model.bic(z), converged=model.converged_,
                         uncertainty=1-model.predict_proba(z).max(1).mean())
        else:
            model = KMeans(k, random_state=seed, n_init=starts).fit(z)
            centers, labels = model.cluster_centers_, model.predict(x)
        yield k, centers, labels, extra


@threadpool_limits.wrap(limits=1)
def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA/"development.csv")
    scores, values, reasons = score(df)
    x = scores.to_numpy(dtype=float)
    assert len(df) == df[ID].nunique() == 50000 and np.all((x >= 0) & (x <= 1))
    for name, table in [("indicators", values), ("reasons", reasons), ("scores", scores)]:
        table.set_index(df[ID]).to_csv(DATA/f"{name}.csv")
    scores.to_csv(DATA/"matrix.csv", index=False)
    summary = scores.describe().T.assign(distinct=scores.round(10).nunique(),
                                         floor=(scores == 0).mean(), ceiling=(scores == 1).mean())
    summary.to_csv(REPORT/"distribution.csv")
    scores.corr(method="spearman").to_csv(REPORT/"spearman.csv")
    evaluation = sample(df, 3000, 43)
    ward = sample(df, 8000, 42)
    df[[ID]].assign(evaluation=df.index.isin(evaluation), ward=df.index.isin(ward)).to_csv(
        DATA/"samples.csv", index=False)
    metrics, trials, centers = [], [], {}
    distances = cdist(x[evaluation], x[evaluation])
    for method in ["KMeans", "KMeans8k", "GMM", "Ward"]:
        train = ward if method in ["Ward", "KMeans8k"] else np.arange(len(df))
        baseline = {}
        for k, c, labels, extra in fit(x, train, method, 42, 30):
            baseline[k] = c, labels[evaluation]
            centers[f"{method}_{k}"] = c.tolist()
            y = labels[train]
            sizes = np.bincount(y)
            metrics.append(dict(method=method, k=k, sizes=" ".join(map(str, sizes)),
                                minimum=sizes.min()/len(y),
                                silhouette=silhouette_score(distances, labels[evaluation], metric="precomputed"),
                                DB=davies_bouldin_score(x[train], y),
                                CH=calinski_harabasz_score(x[train], y), **extra))
        (REPORT/"centers.json").write_text(json.dumps(centers, indent=2))
        pd.DataFrame(metrics).to_csv(REPORT/"quality.csv", index=False)
        print(method, flush=True)
        if method == "KMeans8k":
            continue
        for mode in ["seed", "subsample"]:
            for seed in range(20):
                rows = train if mode == "seed" else train[sample(df.iloc[train], int(.8*len(train)), seed)]
                # Ward has no random initialization. Vary input order to test ties.
                if method == "Ward" and mode == "seed":
                    rows = np.random.default_rng(seed).permutation(rows)
                for k, c, labels, _ in fit(x, rows, method, seed, 1):
                    ref, y = baseline[k]
                    cost = cdist(ref, c)
                    trials.append(dict(method=method, k=k, mode=mode, seed=seed,
                                       ARI=adjusted_rand_score(y, labels[evaluation]),
                                       drift=cost[linear_sum_assignment(cost)].mean()))
            runs = pd.DataFrame(trials)
            runs.to_csv(REPORT/"trials.csv", index=False)
            runs.groupby(["method","k","mode"]).agg(
                mean_ARI=("ARI","mean"), min_ARI=("ARI","min"), mean_drift=("drift","mean"),
                sd_drift=("drift","std")).to_csv(REPORT/"stability.csv")


if __name__ == "__main__":
    main()
