"""Adult profiling sensitivity. Never fit on test rows or persist estimators."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score)
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from ..experiment_04.compare import sample, DATA, REPORT, ID, GEO, score, DIMS
from ..experiment_04.foundation import RAW
from backend.src.financial_inclusion.experiment_05.direct import frozen

OUT = REPORT.parents[1]/"final_verification"/"adults"


def ages():
    raw = pd.read_csv(RAW, usecols=[ID, GEO, "age"], index_col=ID)
    m = pd.read_csv(DATA/"split_manifest.csv", index_col=ID)
    assert raw.index.is_unique and m.index.is_unique
    assert set(m.split)=={"development","test"}
    assert raw.loc[m.index,GEO].equals(m[GEO])
    rows=[]
    for part,df in [("raw",raw),("eligible",raw.loc[m.index])]+[
            (s,raw.loc[g.index]) for s,g in m.groupby("split")]:
        age=pd.to_numeric(df.age,errors="coerce")
        valid=age.between(15,120)&age.mod(1).eq(0)
        adult=valid&age.ge(18)
        rows.append(dict(split=part,n=len(df),missing=df.age.isna().sum(),
                         invalid=(~valid&df.age.notna()).sum(),under18=(valid&~adult).sum(),
                         adults=adult.sum(),adult_pct=100*adult.mean(),economies=df[GEO].nunique(),
                         adult_economies=df.loc[adult,GEO].nunique(),**age[valid].describe().to_dict()))
        if part in ("development","test"):
            saved=pd.read_csv(DATA/f"{part}.csv",usecols=[ID,"age"],index_col=ID)
            pd.testing.assert_series_equal(saved.age,df.age)
    audit=pd.DataFrame(rows)
    audit.to_csv(OUT/"age_audit.csv",index=False)
    print(audit.to_string(index=False),flush=True)
    assert not audit[["missing","invalid"]].to_numpy().any()
    age=raw.loc[m.index,"age"]
    pd.crosstab(age,m.split).to_csv(OUT/"age_years.csv")
    groups=pd.cut(age,[14,17,24,34,44,54,64,120],labels=["15–17","18–24","25–34","35–44","45–54","55–64","65+"])
    pd.crosstab(groups,m.split).to_csv(OUT/"age_bands.csv")
    return m.index[m.split=="development"]


@threadpool_limits.wrap(limits=1)
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    ids=ages()
    df=pd.read_csv(DATA/"development.csv",index_col=ID)
    assert df.index.equals(ids)
    full=score(df)[0]
    pd.testing.assert_frame_equal(full,pd.read_csv(DATA/"scores.csv",index_col=0))
    model,_=frozen()
    centers=np.array([p["center"] for p in model["profiles"]])
    names=np.array([p["id"] for p in model["profiles"]])
    ref=full.mean().values
    np.testing.assert_allclose(ref,[model["reference"][d] for d in DIMS])
    orig=cdist(full,centers).argmin(1)
    assert np.array_equal(names[orig],pd.read_csv(DATA/"development_labels.csv",index_col=0).loc[ids,"profile"])
    mask=df.age.ge(18).values
    adults=df.loc[mask]
    x=full.loc[mask].to_numpy()
    a=x.mean(0)
    y=orig[mask]
    pd.DataFrame(dict(dimension=DIMS,original=100*ref,adult=100*a,delta=100*(a-ref))).to_csv(OUT/"references.csv",index=False)
    ev=sample(adults,3000,43)
    distances=cdist(x[ev],x[ev])
    quality=[]
    candidates=[]
    baselines={}
    for k in range(2,7):
        km=KMeans(k,random_state=42,n_init=30).fit(x)
        z=km.predict(x)
        c=km.cluster_centers_
        baselines[k]=z[ev]
        quality.append(dict(k=k,silhouette=silhouette_score(distances,z[ev],metric="precomputed"),
                            DB=davies_bouldin_score(x,z),CH=calinski_harabasz_score(x,z),
                            min_pct=np.bincount(z).min()*100/len(z)))
        for i,v in enumerate(c):
            candidates.append(dict(k=k,label=i,n=sum(z==i),pct=100*np.mean(z==i),**dict(zip(DIMS,100*v))))
        if k==4:
            counts=pd.crosstab(y,z).to_numpy()
            _,order=linear_sum_assignment(-counts)
            aligned=np.argsort(order)[z]
            new=c[order]
            pd.DataFrame(counts[:,order],index=names,columns=names).to_csv(OUT/"transition.csv")
            info=dict(ari=adjusted_rand_score(y,z),agreement=float(np.mean(y==aligned)),
                      changed=int(sum(y!=aligned)),aligned_order=order.tolist(),sklearn=sklearn.__version__,
                      adult_silhouette_frozen=silhouette_score(distances,y[ev],metric="precomputed"),
                      max_center_change_points=float(abs(new-centers).max()*100))
            print(info,flush=True)
            (OUT/"agreement.json").write_text(json.dumps(info,indent=2))
    pd.DataFrame(quality).to_csv(OUT/"quality.csv",index=False)
    pd.DataFrame(candidates).to_csv(OUT/"candidates.csv",index=False)
    details=[]
    shares=[]
    for label,data,pred,r in [("original",full.values,orig,ref),("adult_frozen",x,y,ref),
                              ("adult_referenced",x,y,a),("adult_refit",x,aligned,a)]:
        for j,name in enumerate(names):
            block=data[pred==j]*100
            means=block.mean(0)
            gaps=np.maximum(100*r-means,0)
            top=[DIMS[i] for i in np.argsort(-gaps,kind="stable") if gaps[i]>0][:2]
            shares.append(dict(stage=label,profile=name,n=len(block),pct=100*len(block)/len(data),
                               priorities=" / ".join(top) or "None"))
            for i,d in enumerate(DIMS):
                details.append(dict(stage=label,profile=name,dimension=d,mean=means[i],
                    sd=block[:,i].std(ddof=1),q25=np.percentile(block[:,i],25),
                    median=np.median(block[:,i]),q75=np.percentile(block[:,i],75),
                    reference=r[i]*100,gap=gaps[i],original_center=centers[j,i]*100,
                    adult_center=new[j,i]*100,center_delta=(new[j,i]-centers[j,i])*100))
    pd.DataFrame(details).to_csv(OUT/"dimensions.csv",index=False)
    pd.DataFrame(shares).to_csv(OUT/"profiles.csv",index=False)
    trials=[]
    for starts in [1,30]:
        for mode in ["seed","subsample"]:
            for seed in range(20):
                train=x if mode=="seed" else x[sample(adults,int(.8*len(x)),seed)]
                for k in range(2,7):
                    fit=KMeans(k,n_init=starts,random_state=seed).fit(train)
                    ari=adjusted_rand_score(baselines[k],fit.predict(x[ev]))
                    trials.append(dict(starts=starts,mode=mode,seed=seed,k=k,ARI=ari))
            print(starts,mode,flush=True)
            runs=pd.DataFrame(trials)
            runs.to_csv(OUT/"trials.csv",index=False)
            runs.groupby(["starts","mode","k"]).ARI.agg(["count","mean","std","min","max"]).to_csv(OUT/"stability.csv")


if __name__=="__main__":
    main()
