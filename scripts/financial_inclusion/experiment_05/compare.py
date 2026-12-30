"""Read-only comparison on development scores, independent of assistance training."""
import json
from time import perf_counter

import numpy as np
import pandas as pd

from backend.src.financial_inclusion.experiment_05.direct import DEV,OLD,OUT,frozen,explain
from backend.src.financial_inclusion.experiment_04.explain import evidence


def main():
    model,cfg = frozen()
    surrogate = json.loads((OLD/"batch03/linear_shap.json").read_bytes())
    rows = pd.read_csv(DEV/"scores.csv",index_col=0).sample(2000,random_state=42).to_dict("records")
    times = {}
    for label,fn,params in [("04",evidence,surrogate),("05",explain,cfg)]:
        elapsed = []
        for _ in range(5):
            start = perf_counter()
            records = [fn(row,model,params) for row in rows]
            elapsed.append(1000*(perf_counter()-start)/len(rows))
        times[label] = dict(mean_ms=elapsed,median_ms=np.median(elapsed))
        if label=="04":
            direct = [r["profile"] for r in records]
            times[label]["disagreements"] = sum(r["status"]=="disagreement" for r in records)
        else:
            assert direct==[r["assigned"] for r in records]
    print(times)
    (OUT/"timings.json").write_text(json.dumps(times,indent=2))


if __name__=="__main__":
    main()
