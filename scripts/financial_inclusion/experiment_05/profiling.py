"""Development parity, reference distribution and direct SHAP validation."""
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from backend.src.financial_inclusion.experiment_05.direct import (
    DIMS, OUT, OLD, DEV, MODEL, FORM, digest, pairwise, explain, frozen)
from backend.src.financial_inclusion.experiment_04.scores import score, gaps, top_two

ID = "wpid_random"


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    model = json.loads(MODEL.read_bytes())
    data = pd.read_csv(DEV/"development.csv",index_col=ID)
    scores = score(data)[0]
    assert data.index.is_unique and len(data)==50000
    pd.testing.assert_frame_equal(scores,pd.read_csv(DEV/"scores.csv",index_col=ID))
    prev = pd.read_csv(DEV/"development_gaps.csv",index_col=ID)
    delta = gaps(scores,model["reference"])
    pd.testing.assert_frame_equal(delta,prev[DIMS])
    assert [top_two(row) for row in delta.to_dict("records")] == [
        [s for s in row if isinstance(s,str)] for row in prev[["first","second"]].values]
    centers = np.array([p["center"] for p in model["profiles"]])
    ids = np.array([p["id"] for p in model["profiles"]])
    x = scores.to_numpy()
    mean = x.mean(0)
    a,b,dist,m,base,phi = pairwise(x,centers,mean)
    assert np.array_equal(ids[a],prev.profile)
    pg = gaps(scores.groupby(ids[a]).mean(),model["reference"])
    np.testing.assert_allclose(pg,pd.read_csv(OLD/"batch02/profile_gaps.csv",index_col=0))
    pg.to_csv(OUT/"profile_gaps.csv")
    error = abs(base+phi.sum(1)-m).max()
    assert error<1e-10
    cfg = dict(model=digest(MODEL),form=digest(FORM),mean=mean.tolist(),boundary=np.quantile(m,.05),
               background="all 50000 development rows",dimension_order=DIMS,version="05.1")
    (OUT/"profile.json").write_text(json.dumps(cfg,indent=2))
    frozen.cache_clear()
    frozen()
    absphi = pd.DataFrame(abs(phi),columns=DIMS)
    combined = pd.concat([absphi.mean().to_frame().T.rename(index={0:"Overall"}),absphi.groupby(ids[a]).mean()])
    combined.to_csv(OUT/"importance.csv")
    pairs = absphi.groupby([ids[a],ids[b]]).mean()
    pairs.index.names = ["assigned","alternative"]
    pairs["count"] = absphi.groupby([ids[a],ids[b]]).size()
    pairs.to_csv(OUT/"pairs.csv")
    for name,frame in [("importance",combined),("pairs",pairs[DIMS])]:
        ax = frame.plot.barh(figsize=(10,7),width=.85)
        ax.set_xlabel("Mean absolute contribution to squared distance difference")
        plt.tight_layout()
        plt.savefig(OUT/f"{name}.png",dpi=140)
        plt.close()
    checks = []
    for i,j in sorted(set(zip(a,b))):
        rows = np.where((a==i)&(b==j))[0]
        rows = rows[np.argsort(m[rows])[::max(1,len(rows)//25)]]
        def distance(z):
            return ((z-centers[j])**2).sum(1)-((z-centers[i])**2).sum(1)
        # The distribution mean is sufficient for an affine function.
        exact = shap.ExactExplainer(distance,mean[None,:])(x[rows])
        checks.append([ids[i],ids[j],len(rows),abs(exact.values-phi[rows]).max(),
                       abs(exact.base_values-base[rows]).max()])
    check = pd.DataFrame(checks,columns=["assigned","alternative","n","phi_error","base_error"])
    assert check[["phi_error","base_error"]].max().max()<1e-10
    check.to_csv(OUT/"exact.csv",index=False)
    for i,label in enumerate(ids):
        rows = np.where(a==i)[0]
        r = rows[np.argmin(dist[rows,i])]
        shap.plots.waterfall(shap.Explanation(phi[r],base_values=base[r],data=x[r],feature_names=DIMS),show=False)
        plt.title(f"{label} vs {ids[b[r]]} | squared distance margin")
        plt.savefig(OUT/f"{label}.png",bbox_inches="tight",dpi=130)
        plt.close()
    examples = scores.iloc[:2000].to_dict("records")
    start = perf_counter()
    for row in examples:
        explain(row,model,cfg)
    report = dict(rows=len(x),mismatches=0,additivity_error=error,exact_rows=int(check.n.sum()),
                  exact_error=check.phi_error.max(),mean_ms=(perf_counter()-start)*1000/len(examples),
                  boundary=cfg["boundary"],shap=shap.__version__)
    print(report)
    (OUT/"parity.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
