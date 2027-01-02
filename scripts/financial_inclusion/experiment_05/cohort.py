"""Audit the raw source and freeze all partitions before training."""
import hashlib
import json

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from backend.src.financial_inclusion.experiment_05.direct import DATA, OUT, DEV, OLD
from backend.src.financial_inclusion.experiment_05.features import SHORT,RICH,encode,enough,fields

ID = "wpid_random"
RAW = DEV.parent/"raw/findex_microdata_2025_labelled_update112425.csv"
META = "economycode regionwb female age educ inc_q emp_in urbanicity wgt".split()


def main():
    DATA.mkdir(parents=True,exist_ok=True)
    source = hashlib.sha256(RAW.read_bytes()).hexdigest()
    assert source == json.loads((OLD/"audit.json").read_bytes())["sha256"]
    d = pd.read_csv(RAW,index_col=ID,low_memory=False)
    assert d.index.is_unique
    pd.crosstab(d.account_fin,d.fin11_2.fillna(-1)).to_csv(OUT/"routing.csv")
    assert d.loc[d.fin11_2.notna(),"account_fin"].eq(0).all()
    z = d[d.fin11_2.isin([1,2])].sort_index()
    assert z.account.eq(z.account_mob.fillna(0)).all()
    audit = []
    for key in list(fields)+["account_mob"]:
        for phone,group in z.groupby("con1"):
            audit.append(dict(field=key,phone=phone,n=len(group),missing=group[key].isna().sum(),
                              codes=json.dumps(group[key].value_counts().to_dict())))
        if key in fields:
            assert set(z[key].dropna())<=set(fields[key]["options"])
    pd.DataFrame(audit).to_csv(OUT/"coverage.csv",index=False)
    x = encode(z)
    ok = enough(x,SHORT) & enough(x,RICH)
    x = x[ok]
    y = z.loc[x.index,"fin11_2"].astype(int)-1
    previous = pd.read_csv(DEV/"split_manifest.csv",index_col=ID).split
    manifest = pd.DataFrame({"previous":previous.reindex(x.index).fillna("new")})
    new = manifest.index[manifest.previous.eq("new")]
    _,test = train_test_split(new,test_size=8525/58525,random_state=42,
                              stratify=y.loc[new]*10+x.loc[new,"con1"])
    manifest["split"] = manifest.previous.replace("new","development")
    manifest.loc[test,"split"] = "test"
    train = manifest.index[manifest.split.eq("development")]
    assert train.intersection(previous[previous=="test"].index).empty
    manifest["fold"] = -1
    for i,(_,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(train,y.loc[train])):
        manifest.loc[train[val],"fold"] = i
    table = pd.crosstab(manifest.previous,manifest.split)
    table.to_csv(OUT/"partitions.csv")
    manifest.to_csv(DATA/"manifest.csv")
    x.assign(target=y).to_csv(DATA/"assistance.csv")
    z.loc[x.index,META].to_csv(DATA/"metadata.csv")
    cfg = dict(source=source,seed=42,short=SHORT,rich=RICH,valid=len(z),economies=z.economycode.nunique(),
               independent=int(z.fin11_2.eq(1).sum()),help=int(z.fin11_2.eq(2).sum()),
               no_phone=int(z.con1.eq(2).sum()),retained=len(x),development=len(train),
               holdout=len(x)-len(train),manifest=hashlib.sha256((DATA/"manifest.csv").read_bytes()).hexdigest())
    print(cfg,table,sep="\n")
    (OUT/"cohort.json").write_text(json.dumps(cfg,indent=2))


if __name__=="__main__":
    main()
