"""Read-only replay of completed research. No training or threshold search."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pypdf
import shap
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn import metrics as sk
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from backend.src.financial_inclusion.experiment_04.contract import fields, states
from backend.src.financial_inclusion.experiment_04.scores import score, DIMS
from backend.src.financial_inclusion.experiment_04.explain import evidence
from backend.src.financial_inclusion.experiment_05.api import form, DESCRIPTIONS
from backend.src.financial_inclusion.experiment_05.direct import frozen, pairwise, explain
from backend.src.financial_inclusion.experiment_05.features import encode, enough, SHORT, RICH
from backend.src.financial_inclusion.experiment_05.support import estimate

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT/"outputs/financial_inclusion"
O = BASE/"final_verification"
DOC = ROOT/"docs/research/financial_inclusion/final_verification"
D = ROOT/"data/financial_inclusion"
A,B = D/"experiment_04", D/"experiment_05"
P,H = BASE/"experiment_04", BASE/"experiment_05"
K,L = P/"batch02",P/"batch03"
ID = "wpid_random"
RAW = D/"raw/findex_microdata_2025_labelled_update112425.csv"
BOOK = Path(os.getenv("FINDEX_BOOK",r"C:\SLIIT\Y4 S1\Research Project\Component 02\codebook_microdata_2025.pdf"))
SHORT_NAMES = ["Connectivity","Access","Usage","Safety","Resilience"]
read = lambda path: pd.read_csv(path,index_col=0)
js = lambda path: json.loads(path.read_bytes())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
stats = {}


def features(d):
    pdf = [p.extract_text() for p in pypdf.PdfReader(BOOK).pages]
    f = form()
    assert f["fields"]==json.loads(json.dumps(fields))
    reasons = [
        "Own phone gates comparability. No score for ownership itself.",
        "Recent reach independent of handset type.",
        "Device functionality. Basic phone can still support some banking.",
        "Frequency as opportunity, not skill.",
        "Broad formal or mobile access. Not a measure of actual use.",
        "Separate card channel. Can disadvantage functional card-free access.",
        "Purchase participation. A zero may reflect lack of opportunity.",
        "Bill channel conditional on paying.",
        "Payroll channel conditional on receiving wages.",
        "Government payment channel conditional on receipt.",
        "Domestic transfers conditional on activity.",
        "One reported protection practice.",
        "Independent credential management conditional on lock.",
        "Saving practice regardless of amount.",
        "Routes emergency ease without ranking sources.",
        "Practical difficulty in obtaining emergency money.",
        "Household buffer after loss of main income."
    ]
    definitions = [
        "Phone for personal calls","Internet use in the last three months (internet in PDF)",
        "Main handset type","Frequency of mobile use","Financial institution or mobile money account",
        "ATM or debit card ownership","Card or mobile purchase in-store or online in past year",
        "Utility payment method in past year","Wage receipt method in past year",
        "Government transfer receipt method in past year","Domestic remittance sent or received in past year",
        "Phone secured by PIN, password or fingerprint","Can change PIN or password independently",
        "Saved or set aside money in past year","Main potential source within 30 days",
        "Difficulty obtaining emergency funds within 30 days","Expense coverage after loss of main household income"
    ]
    rows = []
    for (key,s),reason,definition in zip(fields.items(),reasons,definitions,strict=True):
        label = "internet" if key=="internet_use" else key
        assert label in "".join(pdf[s["page"]-1].split()),key
        assert set(d[key].dropna())<=set(s["options"])
        opt = s["options"]
        mapping = ", ".join(f"{k}→{v[2]:.6g}" for k,v in opt.items() if v[2]!=None)
        codes = " | ".join(f"{k} {v[0]} ({v[1]})" for k,v in opt.items())
        route = " AND ".join(f"{k} in {v}" for k,v in s["show_if"].items()) or "All"
        missing = "Shown unanswered, unknown or refused → unavailable. Hidden → skip."
        if s["structural_zero_if"]:
            missing += " Infer 0 only for "+str(s["structural_zero_if"])
        if key in ["receive_wages","receive_transfers","pay_utilities","domestic_remittances"]:
            missing += " No activity excluded from denominator."
        rows.append([key,s["page"],definition,s["dimension"],codes,
                     mapping if s["role"]=="indicator" else s["role"],route,missing,
                     reason,s["question"],"both sets" if key in SHORT else "rich" if key in RICH else "excluded"])
    for key,page,definition,route,policy,why,role in [
        ("account_fin",3,"Financial institution account including debit card; some ownership inferred from payments","All","Missing → eligibility unknown","Gate on 0. Mobile money alone does not exclude.","eligibility"),
        ("fin11_2",8,"Independent use versus help opening an account","account_fin=0","3/4 or blank unlabelled. Explicit refusal suppresses inference.","1→0 and 2→1. Direct report takes precedence.","outcome")]:
        assert key in pdf[page-1]
        s = f[key]
        rows.append([key,page,definition,"Assistance",str(s["options"]),"None",route,policy,why,s["question"],role])
    ft = pd.DataFrame(rows,columns="variable|PDF page|definition|dimension|codes|profile transformation|eligible|missing|rationale|frontend question|assistance".split("|"))
    ft["raw missing"] = [d[k].isna().sum() for k in ft.variable]
    ft["observed counts"] = [json.dumps(d[k].value_counts().sort_index().to_dict()) for k in ft.variable]
    ft.to_csv(DOC/"FINAL_FEATURE_SELECTION.csv",index=False)
    stats["codebook_sha256"]=sha(BOOK)


def source():
    d = pd.read_csv(RAW,low_memory=False,float_precision="round_trip")
    stats.update(shape=d.shape,duplicates=int(d.duplicated().sum()),missing=int(d.isna().sum().sum()),
                 ids=d[ID].nunique(),economies=d.economycode.nunique(),raw_sha256=sha(RAW))
    assert stats["raw_sha256"]==js(P/"audit.json")["sha256"]==js(H/"cohort.json")["source"]
    assert d[ID].is_unique and d[ID].notna().all() and d.wgt.gt(0).all()
    d=d.set_index(ID)
    features(d)
    s=states(d)
    s.apply(lambda col:col.value_counts()).T.fillna(0).astype(int).to_csv(O/"routing.csv")
    assert not s.isin(["route_conflict","invalid","confirm_account"]).any().any()
    cond=[d.con1.eq(1),d.internet_use.isin([0,1]) & d.con9.isin([1,2]) & d.con12.isin([1,2,3,4,7]),
          d.account.isin([0,1]) & d.fin2.isin([1,2]),d.merchantpay_dig.isin([0,1]) &
          d[["pay_utilities","receive_wages","receive_transfers"]].isin([1,2,3,4]).all(axis=1) &
          d.domestic_remittances.isin([1,2,3]),(d.con18.eq(2)&d.con19.isna())|(d.con18.eq(1)&d.con19.isin([1,2])),
          d.saved.isin([0,1]) & d.fin24b.isin([1,2,3,4]) & ((d.fin24.eq(7)&d.fin24a.isna())|
          (d.fin24.between(1,6)&d.fin24a.isin([1,2,3])))]
    valid = pd.Series(True,index=d.index)
    funnel = []
    def stage(path,label,mask):
        funnel.append([path,label,int(mask.sum()),d.loc[mask,"economycode"].nunique(),int((mask & d.con1.eq(2)).sum())])
    stage("Both","Raw",valid)
    for name,rule in zip(["Phone"]+DIMS,cond):
        valid &= rule
        stage("Profile",name,valid)
    m=read(A/"split_manifest.csv")
    assert m.index.is_unique and set(m.index)==set(d.index[valid])
    for split in ["development","test"]:
        frame=pd.read_csv(A/f"{split}.csv",index_col=ID,float_precision="round_trip")
        assert frame.index.equals(m.index[m.split==split])
        pd.testing.assert_frame_equal(frame,d.loc[frame.index,frame.columns],check_dtype=False)
        stage("Profile",split,d.index.isin(frame.index))
    assert d.loc[d.fin11_2.notna(),"account_fin"].eq(0).all()
    pd.crosstab(d.account_fin,d.fin11_2.fillna(-1)).to_csv(O/"target_routing.csv")
    stage("Help","No FI account",d.account_fin.eq(0))
    z=d[d.fin11_2.isin([1,2])].sort_index()
    stage("Help","Labelled",d.index.isin(z.index))
    x=encode(z)
    ok=enough(x,SHORT)&enough(x,RICH)
    h=read(B/"manifest.csv")
    assert h.index.equals(x.index[ok]) and h.index.is_unique
    assert sha(B/"manifest.csv")==js(H/"cohort.json")["manifest"]
    table=read(B/"assistance.csv")
    pd.testing.assert_frame_equal(x[ok],table[RICH])
    assert table.target.equals((z.loc[h.index,"fin11_2"]-1).astype(int))
    assert h.previous.equals(m.split.reindex(h.index).fillna("new"))
    assert (h.previous.eq("new")|h.previous.eq(h.split)).all()
    pd.crosstab(h.previous,h.split).to_csv(O/"overlap.csv")
    assert set(table.columns)==set(RICH+["target"])
    assert set(RICH).isdisjoint({"account_fin","fin11_2","profile","female","age","regionwb","economycode","wgt",ID})
    new=h.index[h.previous.eq("new")]
    _,reserved=train_test_split(new,test_size=8525/58525,random_state=42,
                                  stratify=table.loc[new,"target"]*10+table.loc[new,"con1"])
    assert set(reserved)==set(new[h.loc[new,"split"].eq("test")])
    for part in ["eligible","development","test"]:
        idx=h.index if part=="eligible" else h.index[h.split==part]
        stage("Help",part,d.index.isin(idx))
    pd.DataFrame(funnel,columns=["path","stage","rows","economies","without_phone"]).to_csv(O/"cohorts.csv",index=False)
    stats.update(mobile_only=int(z.account.eq(1).sum()),merchant_conflict=int((d.merchantpay_dig.eq(1)&d.anydigpayment.eq(0)).sum()),
                 eligible_labelled=int(len(z)),labelled_independent=int(z.fin11_2.eq(1).sum()),labelled_help=int(z.fin11_2.eq(2).sum()))
    pd.crosstab(h.split,table.target).to_csv(O/"target_counts.csv")
    return d,m,h,table


def profiling(d,m):
    model,cfg = frozen()
    r=d.loc[m.index]
    payment=r[["receive_wages","receive_transfers","pay_utilities","domestic_remittances"]]
    n=1+payment.lt([4,4,4,3]).sum(axis=1)
    levels=r.con12.map({1:1,2:.75,3:.5,4:.25,7:0})
    ease=r.fin24a.map({1:.25,2:.5,3:1}).mask(r.fin24.eq(7),0)
    x=pd.DataFrame(dict(zip(DIMS,[
        (r.internet_use+r.con9.eq(1)+levels)/3,(r.account+r.fin2.eq(1))/2,
        (r.merchantpay_dig+payment.eq(1).sum(axis=1))/n,
        (r.con18.eq(1).astype(int)+r.con19.eq(1))/2,(r.saved+ease+(r.fin24b-1)/3)/3])),index=r.index)
    assert x.notna().all().all() and x.min().min()>=0 and x.max().max()<=1
    pd.testing.assert_frame_equal(x,score(r)[0])
    dev=x[m.split=="development"]
    test=x[m.split=="test"]
    pd.testing.assert_frame_equal(dev,read(A/"scores.csv"))
    pd.testing.assert_frame_equal(test,read(A/"batch03/test_scores.csv"))
    desc=dev.describe().T.assign(floor=dev.eq(0).mean(),ceiling=dev.eq(1).mean(),distinct=dev.round(10).nunique())
    desc.to_csv(O/"distribution.csv")
    dev.corr(method="spearman").to_csv(O/"correlations.csv")
    np.testing.assert_allclose(dev.mean(),list(model["reference"].values()))
    np.testing.assert_allclose(dev.mean(),cfg["mean"])
    centers=np.array([q["center"] for q in model["profiles"]])
    names=np.array([q["id"] for q in model["profiles"]])
    distances=cdist(x,centers,"sqeuclidean")
    labels=pd.Series(names[distances.argmin(1)],index=x.index)
    ids=labels.loc[dev.index]
    prev=read(A/"development_gaps.csv")
    assert ids.equals(prev.profile) and ids.equals(read(A/"development_labels.csv").profile)
    gaps=(dev.mean()-dev).clip(lower=0)
    np.testing.assert_allclose(gaps,prev[DIMS],atol=1e-12)
    ranks=[[DIMS[k] for k in np.argsort(-row,kind="stable") if row[k]>0][:2] for row in gaps.values]
    assert ranks==[[v for v in row if isinstance(v,str)] for row in prev[["first","second"]].values]
    means=dev.groupby(ids).mean()
    pg=(dev.mean()-means).clip(lower=0)
    np.testing.assert_allclose(pg,read(K/"profile_gaps.csv"),atol=1e-12)
    stats["max_centroid_mean_difference"]=abs(means.to_numpy()-centers).max()
    sizes=ids.value_counts().sort_index()
    weights=r.loc[ids.index,"wgt"]
    profile=means.mul(100).assign(n=sizes,percent=sizes/len(dev)*100,weighted_percent=weights.groupby(ids).sum()/weights.sum()*100)
    profile["name"]=[q["name"] for q in model["profiles"]]
    profile["description"]=[DESCRIPTIONS[k] for k in names]
    profile["largest_positive_gaps"]=[" / ".join(f"{k} {100*v:.2f}" for k,v in row.nlargest(2).items() if v>0) or "None" for _,row in pg.iterrows()]
    profile["support"]=["Assisted access and private screen-lock guidance","Protect devices while retaining usable channels",
                        "Explore suitable accounts and relevant payment options","Check for personal shortfalls and preferences"]
    profile.to_csv(O/"profiles.csv",index_label="profile")
    pg.mul(100).to_csv(O/"gaps.csv")
    comparisons=json.loads((K/"centers.json").read_bytes())
    quality=pd.read_csv(K/"quality.csv")
    samples=read(A/"samples.csv")
    evaluation=dev.loc[samples.evaluation]
    pdist=cdist(evaluation,evaluation)
    for index,row in quality.iterrows():
        if row.method.startswith("KMeans"):
            c=np.array(comparisons[f"{row.method}_{row.k}"])
            train=dev.loc[samples.ward] if row.method=="KMeans8k" else dev
            y=cdist(train,c).argmin(1)
            np.testing.assert_array_equal(np.bincount(y),list(map(int,row.sizes.split())))
            values=[sk.silhouette_score(pdist,cdist(evaluation,c).argmin(1),metric="precomputed"),
                    sk.davies_bouldin_score(train,y),sk.calinski_harabasz_score(train,y)]
            np.testing.assert_allclose(values,[row.silhouette,row.DB,row.CH],atol=1e-8)
        else:
            assert sum(map(int,row.sizes.split()))==(8000 if row.method=="Ward" else 50000)
    quality["verification"]=np.where(quality.method.str.startswith("KMeans"),"recomputed","archived metrics; size checked")
    quality.to_csv(O/"clustering.csv",index=False)
    reports=[]
    for data,kind in [(pd.read_csv(K/"trials.csv"),"single"),(pd.read_csv(K/"multistart.csv").assign(method="KMeans"),"30 starts")]:
        reports.append(data.groupby(["method","k","mode"]).ARI.agg(["count","mean","std","min","max"]).reset_index().assign(protocol=kind))
    st=pd.concat(reports)
    assert st["count"].eq(20).all()
    st.to_csv(O/"stability.csv",index=False)
    pd.read_csv(K/"sensitivity.csv").to_csv(O/"sensitivity.csv",index=False)
    direct_check(dev,centers,ids,model,cfg)
    return dev,test,labels


def direct_check(dev,c,ids,model,cfg):
    x=dev.values
    a,b,dist,margin,base,phi=pairwise(x,c,x.mean(0))
    actual=cdist(x,c,"sqeuclidean")
    np.testing.assert_allclose(dist,actual,atol=1e-13)
    nearest=np.argsort(actual,axis=1,kind="stable")
    np.testing.assert_array_equal(nearest[:,:2],np.c_[a,b])
    assert np.array_equal(ids.to_numpy(),np.array([p["id"] for p in model["profiles"]])[a])
    np.testing.assert_allclose(cfg["boundary"],np.quantile(margin,.05))
    ranks=np.arange(len(x))
    stats.update(direct_additivity=abs(base+phi.sum(1)-margin).max(),near_boundary=int((margin<=cfg["boundary"]).sum()),
                 exact_ties=int((margin==0).sum()),boundary=cfg["boundary"])
    checks=[]
    for i,j in sorted(set(zip(a,b))):
        idx=ranks[(a==i)&(b==j)]
        subset=idx[np.argsort(margin[idx])[::max(1,len(idx)//25)]]
        def fn(z):
            return np.square(z-c[j]).sum(1)-np.square(z-c[i]).sum(1)
        e=shap.ExactExplainer(fn,x.mean(0,keepdims=True))(x[subset])
        checks.append([i,j,len(idx),len(subset),abs(e.values-phi[subset]).max(),abs(e.base_values-base[subset]).max()])
    tab=pd.DataFrame(checks,columns=["assigned","alternative","n","checked","max_error","max_base_error"])
    assert tab.max_error.max()<1e-10 and stats["direct_additivity"]<1e-10
    tab.to_csv(O/"direct_checks.csv",index=False)
    imp=pd.DataFrame(abs(phi),columns=DIMS)
    pd.concat([imp.mean().to_frame("Overall").T,imp.groupby(ids.values).mean()]).to_csv(O/"direct_importance.csv")
    local=[]
    for i in range(4):
        candidates=ranks[a==i]
        n=candidates[actual[candidates,i].argmin()]
        local.append([i,b[n],base[n],margin[n],*phi[n]])
    pd.DataFrame(local,columns=["assigned","alternative","base","margin"]+DIMS).to_csv(O/"direct_local.csv",index=False)
    old=js(L/"linear_shap.json")
    rows=dev.sample(2000,random_state=42).to_dict("records")
    for name,fun,artifact in [("04",evidence,old),("05",explain,cfg)]:
        times=[]
        for _ in range(5):
            start=perf_counter()
            for row in rows:
                fun(row,model,artifact)
            times.append((perf_counter()-start)*1000/len(rows))
        stats["ms_"+name]=float(np.median(times))


def calibration(y,p):
    df=pd.DataFrame({"actual":np.asarray(y),"prediction":np.asarray(p)})
    groups=df.groupby(pd.cut(df.prediction,np.linspace(0,1,11),include_lowest=True),observed=True)
    return groups.agg(n=("actual","size"),observed=("actual","mean"),estimated=("prediction","mean"))


def measure(y,p,help_task):
    pred=(p>=.5).astype(int) if help_task else p
    result=dict(n=len(y),accuracy=sk.accuracy_score(y,pred),balanced=sk.balanced_accuracy_score(y,pred),
                macro_f1=sk.f1_score(y,pred,average="macro"))
    for key,func in [("precision",sk.precision_score),("recall",sk.recall_score)]:
        result[key]=func(y,pred,average="binary" if help_task else "macro",zero_division=0)
    if help_task:
        c=calibration(y,p)
        prec,rec,_=sk.precision_recall_curve(y,p)
        result.update(brier=sk.brier_score_loss(y,p),roc_auc=sk.roc_auc_score(y,p),
                      average_precision=sk.average_precision_score(y,p),pr_auc=sk.auc(rec,prec),
                      ece=(c.n*(c.estimated-c.observed).abs()).sum()/len(y),
                      prevalence=np.mean(y),mean_estimate=np.mean(p))
        result.update(zip(["tn","fp","fn","tp"],sk.confusion_matrix(y,pred,labels=[0,1]).ravel()))
    return result


def crosscheck(y,fold,columns,help_task):
    assert y.index.equals(columns.index) and y.index.equals(fold.index)
    for i,(_,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(columns,y)):
        assert np.array_equal(val,np.flatnonzero(fold.values==i))
    output=[]
    for name,p in columns.items():
        records=[]
        for i in range(5):
            subset=fold.eq(i)
            records.append(measure(y[subset],p[subset],help_task))
        records=pd.DataFrame(records)
        original=pd.read_csv(H/"folds.csv" if help_task else L/"fold_metrics.csv").rename(columns={"balanced_accuracy":"balanced"})
        if help_task:
            kind,model=name.split("_")
            original=original[original["size"]==kind]
        else:
            model=name
        original=original[original.model==model].sort_values("fold")
        common=records.columns.intersection(original.columns)
        np.testing.assert_allclose(records[common],original[common],atol=1e-10)
        for split,summary in [("CV mean",records.mean()),("CV SD",records.std()),("OOF pooled",measure(y,p,help_task))]:
            output.append(dict(task="assistance" if help_task else "profile",model=name,split=split,**dict(summary)))
    return output


def classifiers(dev,test,labels,h,table):
    fold=read(A/"batch03/folds.csv")
    pred=read(A/"batch03/predictions.csv")
    info=js(L/"selection.json")
    assert info["features"]==DIMS and info["selected"]=="logistic"
    for name,expected in info["files"].items():
        assert sha(A/f"batch03/{name}.joblib")==expected
    y=labels.loc[dev.index].map({key:i for i,key in enumerate(info["classes"])})
    assert pred.teacher.equals(labels.loc[test.index]) and test.index.intersection(dev.index).empty
    output=crosscheck(y,fold.fold,fold.drop(columns="fold"),False)
    pd.crosstab(labels.index.isin(dev.index),labels.values).rename(index={True:"development",False:"test"}).to_csv(O/"profile_counts.csv")
    confusion=[]
    hold=read(L/"holdout.csv")
    perf=[]
    for name in info["files"]:
        result=measure(pred.teacher,pred[name],False)
        np.testing.assert_allclose([result["accuracy"],result["balanced"],result["macro_f1"]],
                                   hold.loc[name,["accuracy","balanced_accuracy","macro_f1"]].astype(float))
        output.append(dict(task="profile",model=name,split="test",**result))
        matrix=pd.crosstab(pred.teacher,pred[name])
        np.testing.assert_array_equal(matrix,read(L/f"confusion_{name}.csv"))
        confusion.append(matrix.assign(model=name))
        report=sk.classification_report(pred.teacher,pred[name],output_dict=True)
        for key in info["classes"]:
            perf.append(dict(model=name,profile=key,**report[key]))
    pd.concat(confusion).to_csv(O/"profile_confusion.csv")
    pd.DataFrame(perf).to_csv(O/"profile_class_metrics.csv",index=False)
    saved=np.load(A/"batch03/shap.npz",allow_pickle=False)
    old=js(L/"linear_shap.json")
    bg=pd.read_csv(A/"batch03/backgrounds.csv")
    assert set(bg.values.ravel())<=set(dev.index) and set(saved["ids"])<=set(test.index)
    assert saved["features"].tolist()==DIMS and saved["classes"].tolist()==info["classes"]
    np.testing.assert_allclose(dev.loc[bg["42"]].mean(),old["background_mean"])
    sample=test.loc[saved["ids"]].values
    weights=np.array(old["weights"])
    np.testing.assert_allclose(saved["values"],(sample-old["background_mean"])[:,:,None]*weights.T,atol=1e-10)
    stats["surrogate_additivity"]=abs(saved["values"].sum(1)+saved["base"]-(sample@weights.T+old["intercept"])).max()
    assert stats["surrogate_additivity"]<1e-9
    t=table[h.split.eq("test")]
    train=table[h.split.eq("development")]
    oof=read(B/"oof.csv")
    output+=crosscheck(train.target,h.loc[train.index,"fold"],oof,True)
    config=js(H/"assistance.json")
    selection=js(H/"selection.json")
    assert all(config[k]==v for k,v in selection.items()) and config["keys"]==RICH
    assert sha(B/"classifier.joblib")==config["model_sha256"]
    # Reconstruct frozen probabilities only for missing diagnostics. Do not fit or tune.
    local=[estimate(q,config) for q in t[RICH].to_dict("records")]
    p=pd.Series([v for v,_ in local],index=t.index)
    contributions=pd.DataFrame([e["contributions"] for _,e in local],index=t.index)
    importance=contributions.abs().mean().sort_values(ascending=False)
    np.testing.assert_allclose(importance,read(H/"assistance_importance.csv").iloc[:,0],atol=1e-12)
    importance.to_csv(O/"assistance_importance.csv")
    np.testing.assert_allclose(expit(config["base"]+contributions.sum(axis=1)),p)
    for key in RICH:
        effect=config["effects"][key]
        assert set(table[key].astype(str))<=set(effect["codes"])
        np.testing.assert_allclose(train[key].astype(str).map(effect["codes"]).mean(),effect["mean"])
    raw=read(H/"test_metrics.csv")
    reasons=[]
    policies=[]
    for part,data,est in [("OOF",train,oof.rich_logistic),("test",t,p)]:
        supported=data.con1.isin(config["supported_phone_codes"])
        outside=(est-.5).abs()>=config["width"]
        issued=supported & outside & config["enabled"]
        for reason,mask in [("phone only",~supported&outside),("phone and band",~supported&~outside),
                            ("band only",supported&~outside),("issued",issued)]:
            reasons.append(dict(part=part,reason=reason,n=int(mask.sum()),fraction=mask.mean()))
        for label,mask in [("all",est.notna()),("band alone",outside),("issued",issued)]:
            if part=="test" and label=="band alone":
                continue
            result=measure(data.target[mask],est[mask],True)
            policies.append(dict(part=part,policy=label,coverage=mask.mean(),**result))
            if part=="test":
                for k in raw.columns:
                    if k in result:
                        np.testing.assert_allclose(result[k],raw.loc[label,k],atol=1e-9)
                output.append(dict(task="assistance",model="rich_logistic",split="test "+label,**result))
                calibration(data.target[mask],est[mask]).to_csv(O/f"calibration_{label}.csv")
        if part=="test":
            keep=issued
    prior=measure(t.target,np.full(len(t),train.target.mean()),True)
    output.append(dict(task="assistance",model="prior",split="test all",**prior))
    pd.DataFrame(output).to_csv(DOC/"FINAL_MODEL_COMPARISON.csv",index=False)
    pd.DataFrame(reasons).to_csv(O/"abstentions.csv",index=False)
    pd.DataFrame(policies).to_csv(O/"policy.csv",index=False)
    fpr,tpr,_=sk.roc_curve(t.target,p)
    precision,recall,_=sk.precision_recall_curve(t.target,p)
    pd.DataFrame(dict(fpr=fpr,tpr=tpr)).to_csv(O/"roc.csv",index=False)
    pd.DataFrame(dict(recall=recall,precision=precision)).to_csv(O/"pr.csv",index=False)
    sample=np.flatnonzero(keep)[0]
    contributions.iloc[sample].to_frame("contribution").to_csv(O/"help_local.csv")
    stats["example_probability"]=p.iloc[sample]
    return pred,t,p,keep


def interval(hits,n):
    if not n:return [np.nan]*3
    z=1.95996398454
    p=hits/n
    center=(hits+z*z/2)/(n+z*z)
    half=z*np.sqrt(n*p*(1-p)+z*z/4)/(n+z*z)
    return [p,max(0,center-half),min(1,center+half)]


def subgroups(d,m,h,pred,t,p,keep):
    attrs=d[["economycode","regionwb","female","educ","inc_q","urbanicity","con1","emp_in"]].copy()
    attrs["age"]=pd.cut(d.age,[0,24,34,44,54,64,200],labels=["≤24","25–34","35–44","45–54","55–64","65+"])
    attrs["total"]="All"
    rows=[]
    for key in attrs:
        for value,idx in attrs.groupby(attrs[key].astype("string").fillna("missing")).groups.items():
            for name,manifest,test in [("profiling",m,pred),("assistance",h,t)]:
                eligible=idx.intersection(manifest.index)
                sample=idx.intersection(test.index)
                issued=sample[keep.loc[sample].values] if name=="assistance" else sample
                n=len(sample)
                row=dict(task=name,attribute=key,group=value,original=len(idx),eligible=len(eligible),test=n,
                         issued=len(issued),abstained=n-len(issued))
                def ci(label,hits,den):
                    row.update(zip([label,label+"_lo",label+"_hi"],interval(hits,den)))
                ci("retention",len(eligible),len(idx))
                ci("coverage",len(issued),n)
                for prefix,ii in [("all",sample),("issued",issued)]:
                    if len(ii)<30:continue
                    if name=="profiling":
                        truth=pred.teacher.loc[ii]
                        guess=pred.logistic.loc[ii]
                    else:
                        truth=t.target.loc[ii]
                        guess=p.loc[ii].ge(.5).astype(int)
                        row[prefix+"_observed"]=truth.mean()
                        row[prefix+"_p"]=p.loc[ii].mean()
                        row[prefix+"_brier"]=np.mean((truth-p.loc[ii])**2)
                        if truth.nunique()==2:
                            row[prefix+"_auc"]=sk.roc_auc_score(truth,p.loc[ii])
                    ci(prefix+"_accuracy",int((truth==guess).sum()),len(ii))
                    if truth.nunique()==(4 if name=="profiling" else 2):
                        row[prefix+"_balanced"]=sk.balanced_accuracy_score(truth,guess)
                        row[prefix+"_macro_f1"]=sk.f1_score(truth,guess,average="macro")
                rows.append(row)
    pd.DataFrame(rows).to_csv(O/"subgroups.csv",index=False)
    stats["weighted_help_prevalence"]=np.average(d.loc[h.index,"fin11_2"]-1,weights=d.loc[h.index,"wgt"])

if __name__=="__main__":
    O.mkdir(exist_ok=True,parents=True)
    DOC.mkdir(exist_ok=True,parents=True)
    d,m,h,table=source()
    dev,test,labels=profiling(d,m)
    pred,t,p,keep=classifiers(dev,test,labels,h,table)
    subgroups(d,m,h,pred,t,p,keep)
    (O/"checks.json").write_text(json.dumps(stats,indent=2))
    print(stats)
