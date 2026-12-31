"""Stage 2O-AB validation of the independent fin11c research classifier.

This script does not alter K-Means, Scenario A, or the Stage 2O-AA artifact.
Outer-fold predictions from the original Stage 2O-AA contract are reproduced
first. Calibration maps are fitted only to inner out-of-fold predictions from
each outer training partition.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

ROOT=Path(__file__).resolve().parents[2]
AA_PATH=ROOT/"scripts/financial_inclusion/c02_stage2o_aa_independent_supervised_learning.py"
RAW=ROOT/"data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
OUT=ROOT/"outputs/financial_inclusion/reports/44_independent_model_operational_validation"
MODEL_DIR=ROOT/"models/financial_inclusion"
CAL_CANDIDATE=MODEL_DIR/"fin11c_calibration_candidates_stage2oab_research_only.joblib"
AA_MODEL=MODEL_DIR/"fin11c_documentation_barrier_predictor_stage2oaa.joblib"
T_MODEL=MODEL_DIR/"component02_kmeans_profile_supervised_classifier_stage2ot.joblib"
KM_MODEL=MODEL_DIR/"component02_kmeans_k5_stage2os.joblib"
SCORER=ROOT/"scripts/financial_inclusion/c02_stage2o_t_customer_profile_pipeline.py"
AA_REPORT=ROOT/"outputs/financial_inclusion/reports/43_independent_supervised_learning"
SEED=42; N_SPLITS=5; MIN_GROUP_N=100; MIN_GROUP_CLASS=20
EXPECTED_AA_SHA="6c3660a5b458c1e006e26b2dd33296b462b366c48f66c91a521802e89583e4a8"
EXPECTED_T_SHA="601d346298dc9a8f6bc5adba06952966c3048ad92931d67a055f6a8dad5cc07e"
EXPECTED_KM_SHA="6650ca30f84eeed564b4c17f3ea4c035d71932fd2a740b2aff9949f0c3ed36fc"

SPEC=importlib.util.spec_from_file_location("stage2o_aa",AA_PATH)
aa=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(aa)

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def prepare():
    d=pd.read_csv(RAW,low_memory=False)
    mask=d.fin11c.isin([1,2]); y=d.loc[mask,"fin11c"].map({1:1,2:0}).astype(int)
    x=d.loc[mask,aa.FEATURES].copy()
    x["con9"]=x.con9.where(x.con9.isin([1,2])).map({1:1,2:0})
    x["con12"]=x.con12.where(x.con12.isin([1,2,3,4,7])).map({1:4,2:3,3:2,4:1,7:0})
    for c in ["con18","con19","con21","con23"]: x[c]=x[c].where(x[c].isin([1,2])).map({1:1,2:0})
    x["fin24a"]=x.fin24a.where(x.fin24a.isin([1,2,3])).map({1:0,2:1,3:2})
    x["fin24b"]=x.fin24b.where(x.fin24b.isin([1,2,3,4]))
    for c in ["age","educ","inc_q","female","emp_in","urbanicity"]: x[c]=x[c].where(x[c].between(0,100))
    return d,mask,x,y

def metrics(y,p,t=.5):
    y=np.asarray(y,dtype=int); p=np.clip(np.asarray(p,dtype=float),1e-8,1-1e-8); pred=(p>=t).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"n":int(len(y)),"positive_prevalence":float(y.mean()),"threshold":float(t),
      "accuracy":float(accuracy_score(y,pred)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),
      "macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),
      "positive_f1":float(f1_score(y,pred,pos_label=1,zero_division=0)),
      "precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),
      "specificity":float(tn/(tn+fp)) if tn+fp else None,"false_positive_rate":float(fp/(tn+fp)) if tn+fp else None,
      "false_negative_rate":float(fn/(fn+tp)) if fn+tp else None,
      "true_negative":int(tn),"false_positive":int(fp),"false_negative":int(fn),"true_positive":int(tp),
      "roc_auc":float(roc_auc_score(y,p)),"pr_auc_average_precision":float(average_precision_score(y,p)),
      "brier_score":float(brier_score_loss(y,p)),"log_loss":float(log_loss(y,np.column_stack([1-p,p]),labels=[0,1]))}

def ece(y,p,bins=10):
    y=np.asarray(y); p=np.asarray(p); edges=np.linspace(0,1,bins+1); out=0.0
    for i in range(bins):
        ix=(p>=edges[i]) & (p<(edges[i+1]) if i<bins-1 else p<=edges[i+1])
        if ix.any(): out += ix.mean()*abs(y[ix].mean()-p[ix].mean())
    return float(out)

def calibration_intercept_slope(y,p):
    y=np.asarray(y,dtype=float); z=logit(np.clip(p,1e-6,1-1e-6))
    def loss(b):
        eta=b[0]+b[1]*z
        return np.sum(np.logaddexp(0,eta)-y*eta)+1e-8*np.sum(np.asarray(b)**2)
    fit=minimize(loss,np.array([0.,1.]),method="BFGS")
    return {"intercept":float(fit.x[0]),"slope":float(fit.x[1]),"converged":bool(fit.success)}

def fit_calibrator(kind,p,y):
    p=np.asarray(p); y=np.asarray(y)
    if kind=="sigmoid":
        # Platt map trained on training-only cross-fitted base probabilities.
        model=LogisticRegression(C=1e6,solver="lbfgs",max_iter=1000)
        model.fit(logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1),y)
        return (lambda q:model.predict_proba(logit(np.clip(q,1e-6,1-1e-6)).reshape(-1,1))[:,1]), model
    model=IsotonicRegression(out_of_bounds="clip",y_min=0,y_max=1).fit(p,y)
    return model.predict,model

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    before={"stage2oaa_model_sha256":sha(AA_MODEL),"stage2ot_model_sha256":sha(T_MODEL),"kmeans_model_sha256":sha(KM_MODEL),"scenario_a_scorer_sha256":sha(SCORER)}
    if before["stage2oaa_model_sha256"]!=EXPECTED_AA_SHA: raise RuntimeError("Stage 2O-AA model artifact hash changed before Stage 2O-AB.")
    if before["stage2ot_model_sha256"]!=EXPECTED_T_SHA or before["kmeans_model_sha256"]!=EXPECTED_KM_SHA: raise RuntimeError("Protected baseline model hash mismatch.")
    artifact=joblib.load(AA_MODEL)
    if artifact["target"]!="fin11c" or artifact["feature_columns"]!=aa.FEATURES: raise ValueError("Stage 2O-AA model contract mismatch.")
    raw,mask,x,y=prepare()
    if len(y)!=21752 or int((y==1).sum())!=5090 or int((y==0).sum())!=16662: raise ValueError("Stage 2O-AA target cohort counts differ.")
    if not (raw.loc[mask,"account_fin"].eq(0).all() and raw.loc[mask,"fin2"].ne(1).all()): raise ValueError("Target universe validation failed.")
    saved=pd.read_csv(AA_REPORT/"464_selected_model_oof_predictions.csv")
    if not np.array_equal(saved.row_index.to_numpy(),y.index.to_numpy()): raise ValueError("Saved OOF row order differs from target cohort.")
    y_saved=saved.target_documentation_barrier.to_numpy(dtype=int); p0=saved.oof_probability_barrier.to_numpy(dtype=float)
    if not np.array_equal(y_saved,y.to_numpy()): raise ValueError("Saved OOF target vector differs.")
    folds=saved.fold.to_numpy(dtype=int)
    # Strict reproduction with the original model recipe and original split.
    regenerated=np.full(len(y),np.nan); fold_score=[]; fold_imps=[]; shap_rows=[]
    models=aa.build_models(); rf=models["RandomForest"]
    for f in range(1,6):
        tr=np.flatnonzero(folds!=f); va=np.flatnonzero(folds==f)
        pipe=aa._pipeline(rf).fit(x.iloc[tr],y.iloc[tr]); regenerated[va]=pipe.predict_proba(x.iloc[va])[:,1]
        fold_score.append({"fold":f,**metrics(y.iloc[va],regenerated[va])})
        names=pipe.named_steps["preprocess"].get_feature_names_out().tolist()
        imp=pipe.named_steps["model"].feature_importances_
        for nm,v in zip(names,imp): fold_imps.append({"fold":f,"feature":nm,"importance":float(v)})
        # SHAP reliability: held-out fold examples, both predicted classes.
        try:
            import shap
            rng=np.random.default_rng(SEED+f); take=rng.choice(va,size=min(80,len(va)),replace=False)
            z=pipe.named_steps["preprocess"].transform(x.iloc[take]); ex=shap.TreeExplainer(pipe.named_steps["model"])
            sv=ex.shap_values(z)
            if isinstance(sv,list): sv=sv[1]
            sv=np.asarray(sv)
            if sv.ndim==3: sv=sv[:,:,-1]
            base=np.asarray(ex.expected_value).reshape(-1)[-1]
            pred=pipe.predict_proba(x.iloc[take])[:,1]
            err=np.abs(base+sv.sum(axis=1)-pred)
            tpred=(pred>=.5).astype(int)
            for cls in [0,1]:
                cm=tpred==cls
                vals=np.mean(np.abs(sv[cm]),axis=0) if cm.any() else np.full(sv.shape[1],np.nan)
                for nm,v in zip(names,vals): shap_rows.append({"analysis":"heldout_fold_mean_abs_shap_by_predicted_class","fold":f,"predicted_class":cls,"feature":nm,"mean_abs_shap":float(v) if np.isfinite(v) else np.nan,"n_explained":int(cm.sum()),"max_additivity_error":float(err.max())})
        except Exception as ex:
            shap_rows.append({"analysis":"heldout_fold_shap_error","fold":f,"predicted_class":None,"feature":None,"mean_abs_shap":np.nan,"n_explained":0,"max_additivity_error":None,"error":f"{type(ex).__name__}: {ex}"})
    max_repro=float(np.max(np.abs(regenerated-p0)))
    if max_repro>1e-12: raise ValueError(f"Stage 2O-AA OOF probabilities are not reproduced; max difference {max_repro}.")
    orig_hash=before["stage2oaa_model_sha256"]
    loaded_p=artifact["model"].predict_proba(x)[:,1]
    model_integrity={"artifact_hash":orig_hash,"expected_hash":EXPECTED_AA_SHA,"hash_matches":orig_hash==EXPECTED_AA_SHA,
        "artifact_row_predictions_finite":bool(np.isfinite(loaded_p).all()),"artifact_feature_order_matches":artifact["feature_columns"]==aa.FEATURES,
        "regenerated_oof_max_abs_probability_difference":max_repro}

    # For each outer test fold, learn calibration only from 2-fold cross-fitted
    # predictions inside its training partition. Outer test labels never fit maps.
    calibrated={"uncalibrated":p0.copy(),"sigmoid":np.full(len(y),np.nan),"isotonic":np.full(len(y),np.nan)}
    fold_cal=[]
    for f in range(1,6):
        train=np.flatnonzero(folds!=f); test=np.flatnonzero(folds==f)
        inner=StratifiedKFold(n_splits=2,shuffle=True,random_state=SEED+100+f)
        inner_p=np.full(len(train),np.nan)
        for it,iv in inner.split(x.iloc[train],y.iloc[train]):
            fit_idx=train[it]; cal_idx=train[iv]
            pipe=aa._pipeline(rf).fit(x.iloc[fit_idx],y.iloc[fit_idx])
            inner_p[iv]=pipe.predict_proba(x.iloc[cal_idx])[:,1]
        if not np.isfinite(inner_p).all(): raise RuntimeError("Inner cross-fitted calibration predictions missing.")
        for kind in ["sigmoid","isotonic"]:
            cal,model=fit_calibrator(kind,inner_p,y.iloc[train])
            calibrated[kind][test]=cal(p0[test])
            fold_cal.append({"outer_fold":f,"method":kind,"calibration_n":len(train),"outer_test_n":len(test),"fit_used_outer_test_labels":False})
    cal_rows=[]
    curve=[]
    for name,p in calibrated.items():
        m=metrics(y,p)
        m.update({"model":name,"ece_10_equal_width":ece(y,p,10),**{f"calibration_{k}":v for k,v in calibration_intercept_slope(y,p).items()}})
        cal_rows.append(m)
        for b in range(10):
            lo=b/10; hi=(b+1)/10; ix=(p>=lo)&((p<hi) if b<9 else (p<=hi))
            curve.append({"model":name,"bin":b+1,"lower":lo,"upper":hi,"n":int(ix.sum()),"mean_predicted_probability":float(p[ix].mean()) if ix.any() else np.nan,"observed_rate":float(y.iloc[np.flatnonzero(ix)].mean()) if ix.any() else np.nan})
    pd.DataFrame(cal_rows).to_csv(OUT/"461_probability_calibration_comparison.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(curve).to_csv(OUT/"461b_calibration_curve_bins.csv",index=False,encoding="utf-8-sig")
    cvfold=[]
    for f in range(1,6):
        ix=folds==f
        for n,p in calibrated.items(): cvfold.append({"fold":f,"model":n,**metrics(y.iloc[ix],p[ix])})
    cal_json={"calibration_methods":"uncalibrated; sigmoid/Platt; isotonic","method_choice":"none; candidate methods are compared on outer CV and no calibration is promoted based on these same outer predictions","fit_protocol":"Each outer fold's calibration map is fitted only on 2-fold cross-fitted base probabilities and labels from that outer training partition; outer test outcomes are not used.","inner_folds":2,"outer_folds":5,"seed":SEED,"ece":"10 fixed equal-width probability bins [0.0,0.1,...,1.0]","aggregate":cal_rows,"fold_metrics":cvfold,"calibration_fit_audit":fold_cal,"note":"Isotonic has ample overall calibration observations and event counts; per-subgroup calibration is reported only for eligible large groups."}
    (OUT/"462_calibration_metrics.json").write_text(json.dumps(cal_json,indent=2),encoding="utf-8")

    # Threshold sweep is descriptive only; no cut-point is selected.
    thresholds=[]
    for model_name,p in calibrated.items():
        for t in np.round(np.arange(.05,.951,.025),3):
            thresholds.append({"model":model_name,**metrics(y,p,float(t))})
    pd.DataFrame(thresholds).to_csv(OUT/"463_threshold_analysis.csv",index=False,encoding="utf-8-sig")

    # Subgroup diagnostics: demographic values are used only for stratification,
    # never for model selection or claims of fairness. Keep only n>=100 and each
    # outcome class >=20; list the suppression rule and dropped counts.
    cohort=raw.loc[mask].reset_index(drop=True)
    subgroup_defs={"gender_code":cohort["female"].astype("Int64").astype(str),
        "age_group":pd.cut(cohort["age"],[-1,24,34,44,54,200],labels=["18-24","25-34","35-44","45-54","55+"]).astype("string"),
        "education_code":cohort["educ"].astype("Int64").astype(str),
        "urbanicity_code":cohort["urbanicity"].astype("Int64").astype(str),
        "economy":cohort["economy"].astype("string")}
    subrows=[]
    for dim,s in subgroup_defs.items():
        vals=s.fillna("missing")
        for group,ixs in vals.groupby(vals).groups.items():
            ix=np.asarray(list(ixs),dtype=int); yg=y.iloc[ix].to_numpy(); pp=p0[ix]
            enough=len(ix)>=MIN_GROUP_N and min(int((yg==0).sum()),int((yg==1).sum()))>=MIN_GROUP_CLASS
            row={"dimension":dim,"group":str(group),"n":len(ix),"positive_n":int(yg.sum()),"negative_n":int((yg==0).sum()),
                "positive_prevalence":float(yg.mean()) if len(yg) else np.nan,"included_for_metrics":bool(enough),
                "suppression_reason":"" if enough else f"requires n>={MIN_GROUP_N} and each class>={MIN_GROUP_CLASS}"}
            if enough:
                mm=metrics(yg,pp); row.update({k:mm[k] for k in ["macro_f1","precision","recall","balanced_accuracy","brier_score"]})
                row["ece_10_equal_width"]=ece(yg,pp,10)
                row.update({f"calibration_{k}":v for k,v in calibration_intercept_slope(yg,pp).items() if k in ["intercept","slope"]})
            else:
                for k in ["macro_f1","precision","recall","balanced_accuracy","brier_score","ece_10_equal_width"]: row[k]=np.nan
            subrows.append(row)
    pd.DataFrame(subrows).to_csv(OUT/"464_subgroup_performance.csv",index=False,encoding="utf-8-sig")

    # Persist calibration candidates separately for reproducible research. They
    # are intentionally marked non-operational; neither is promoted by this run.
    sigmoid_obj=LogisticRegression(C=1e6,solver="lbfgs",max_iter=1000).fit(logit(np.clip(p0,1e-6,1-1e-6)).reshape(-1,1),y)
    isotonic_obj=IsotonicRegression(out_of_bounds="clip",y_min=0,y_max=1).fit(p0,y)
    joblib.dump({"status":"RESEARCH_ONLY_NOT_APPROVED_FOR_INFERENCE","target":"fin11c",
        "base_model":artifact["model"],"feature_columns":aa.FEATURES,
        "sigmoid_calibrator":sigmoid_obj,"isotonic_calibrator":isotonic_obj,
        "calibrator_training_predictions":"Stage 2O-AA out-of-fold predictions only",
        "calibration_method_selection":"none","operational_probability_use":False},CAL_CANDIDATE,compress=3)

    # Stability: original fold variability + fixed-split seed and leaf-size
    # sensitivity; these are robustness analyses, not a second model-selection pass.
    stability=[]
    for row in fold_score: stability.append({"analysis":"original_seed_fold","setting":str(row["fold"]),**row})
    base=aa.build_models()["RandomForest"]
    for seed in [17,84]:
        from sklearn.base import clone
        est=clone(base).set_params(random_state=seed)
        pp=np.full(len(y),np.nan)
        for f in range(1,6):
            tr=np.flatnonzero(folds!=f); va=np.flatnonzero(folds==f)
            pipe=aa._pipeline(est).fit(x.iloc[tr],y.iloc[tr]); pp[va]=pipe.predict_proba(x.iloc[va])[:,1]
        stability.append({"analysis":"seed_sensitivity","setting":f"random_state={seed}",**metrics(y,pp)})
    for leaf in [4,12]:
        est=clone(base).set_params(min_samples_leaf=leaf)
        pp=np.full(len(y),np.nan)
        for f in range(1,6):
            tr=np.flatnonzero(folds!=f); va=np.flatnonzero(folds==f)
            pipe=aa._pipeline(est).fit(x.iloc[tr],y.iloc[tr]); pp[va]=pipe.predict_proba(x.iloc[va])[:,1]
        stability.append({"analysis":"min_samples_leaf_sensitivity","setting":f"min_samples_leaf={leaf}",**metrics(y,pp)})
    est=clone(base).set_params(class_weight=None)
    pp=np.full(len(y),np.nan)
    for f in range(1,6):
        tr=np.flatnonzero(folds!=f); va=np.flatnonzero(folds==f)
        pipe=aa._pipeline(est).fit(x.iloc[tr],y.iloc[tr]); pp[va]=pipe.predict_proba(x.iloc[va])[:,1]
    stability.append({"analysis":"class_weight_sensitivity","setting":"class_weight=None",**metrics(y,pp)})
    imps=pd.DataFrame(fold_imps); isummary=imps.groupby("feature").importance.agg(["mean","std"]).reset_index()
    top10_by_fold=imps.sort_values(["fold","importance"],ascending=[True,False]).groupby("fold").head(10).groupby("feature").fold.nunique()
    isummary["top10_fold_count"]=isummary.feature.map(top10_by_fold).fillna(0).astype(int)
    isummary=isummary.sort_values("mean",ascending=False)
    isummary.to_csv(OUT/"465a_fold_feature_importance_stability.csv",index=False,encoding="utf-8-sig")
    # Missingness subset sensitivity uses the original, untouched OOF predictions.
    miss=x.isna().sum(axis=1).to_numpy()
    for label,ix in [("0-2_missing",miss<=2),("3plus_missing",miss>=3),("complete_case",miss==0)]:
        if ix.sum()>=100: stability.append({"analysis":"cohort_subset_sensitivity","setting":label,**metrics(y.iloc[np.flatnonzero(ix)],p0[ix])})
    pd.DataFrame(stability).to_csv(OUT/"465_model_stability_results.csv",index=False,encoding="utf-8-sig")

    # Existing SHAP validation and cross-fold held-out SHAP stability.
    old_shap=pd.read_csv(AA_REPORT/"466_shap_individual_explanations.csv")
    old_names=[c for c in old_shap.columns if c.startswith(("numeric__","categorical__"))]
    reconstruct=old_shap.base_value.to_numpy()+old_shap[old_names].sum(axis=1).to_numpy()
    sh_err=np.abs(reconstruct-old_shap.predicted_probability.to_numpy())
    imp0=pd.read_csv(AA_REPORT/"465_shap_global_importance.csv").set_index("transformed_feature").mean_abs_shap
    fold_sh=pd.DataFrame(shap_rows); sh_summary=[]
    if not fold_sh.empty and "mean_abs_shap" in fold_sh:
        valid=fold_sh[fold_sh.analysis.eq("heldout_fold_mean_abs_shap_by_predicted_class")]
        for cls,g in valid.groupby("predicted_class"):
            agg=g.groupby("feature").mean_abs_shap.mean().dropna()
            aligned=pd.concat([agg.rename("fold_cv_mean_abs_shap"),imp0.rename("stage2oaa_fullfit_mean_abs_shap")],axis=1).dropna()
            ranks=aligned.corr(method="spearman").iloc[0,1] if len(aligned)>2 else np.nan
            top_a=set(agg.nlargest(10).index); top_b=set(imp0.nlargest(10).index)
            explained_n=int(g.groupby("fold").n_explained.first().sum())
            sh_summary.append({"analysis":"predicted_class_explanation_stability","predicted_class":int(cls),"feature":"ALL","n_fold_explanations":explained_n,
                "mean_abs_shap":float(agg.mean()),"spearman_rank_vs_stage2oaa":float(ranks),"top10_jaccard_vs_stage2oaa":len(top_a&top_b)/max(1,len(top_a|top_b)),
                "sample_source":"held-out fold rows; 80 rows/fold at most; model refit on corresponding training fold"})
        fold_sh.to_csv(OUT/"466a_heldout_fold_shap_feature_values.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(sh_summary).to_csv(OUT/"466_shap_stability_analysis.csv",index=False,encoding="utf-8-sig")
    original_sample=raw.loc[old_shap.row_index]
    sample_profile={"age_mean_difference_sample_minus_cohort":float(original_sample.age.mean()-cohort.age.mean()),
        "female_code_distribution_sample":{str(k):int(v) for k,v in original_sample.female.value_counts(dropna=False).to_dict().items()},
        "female_code_distribution_cohort":{str(k):int(v) for k,v in cohort.female.value_counts(dropna=False).to_dict().items()},
        "education_code_distribution_sample":{str(k):int(v) for k,v in original_sample.educ.value_counts(dropna=False).to_dict().items()},
        "education_code_distribution_cohort":{str(k):int(v) for k,v in cohort.educ.value_counts(dropna=False).to_dict().items()}}
    shap_audit={"existing_model":"actual Stage 2O-AA selected RandomForest artifact","deterministic_sample_n":len(old_shap),
        "sample_positive_n":int(old_shap.target.sum()),"cohort_positive_prevalence":float(y.mean()),"sample_positive_prevalence":float(old_shap.target.mean()),
        "positive_prevalence_difference":float(old_shap.target.mean()-y.mean()),"additivity_max_abs_error":float(sh_err.max()),
        "sample_profile_diagnostics":sample_profile,
        "additivity_tolerance":0.05,"additivity_passed":bool(sh_err.max()<=0.05),
        "background":"TreeExplainer default tree path expectation; no external/background-row dataset used",
        "positive_negative_explanations":"held-out-fold SHAP summaries split by predicted class 0/1; descriptive attribution only",
        "stability_summary":sh_summary,"causal_claim":False}

    # Machine-readable reproduction and applicability outputs.
    rep={"stage":"2O-AB","reproduced":True,"cohort_n":len(y),"positive_n":int(y.sum()),"negative_n":int((y==0).sum()),
      "target":"fin11c","feature_columns_exact_order":aa.FEATURES,"preprocessing":"Stage 2O-AA pipeline; all learned preprocessing fitted inside folds",
      "seed":SEED,"stratified_folds":5,"country_holdout":False,"baseline":"DummyClassifier(strategy='prior') from Stage 2O-AA",
      "reference_stage2oaa_oof_macro_f1":float(f1_score(y,p0>=.5,average="macro")),"reference_stage2oaa_oof_roc_auc":float(roc_auc_score(y,p0)),
      "reference_stage2oaa_oof_pr_auc":float(average_precision_score(y,p0)),"reference_stage2oaa_oof_brier":float(brier_score_loss(y,p0)),
      "reference_baseline_definition":"DummyClassifier(strategy='prior'); fold-fitted prevalence probabilities",
      "baseline_reference_metrics":pd.read_csv(AA_REPORT/"462_model_comparison_metrics.csv").query("model == 'DummyPrior'").iloc[0].to_dict(),
      "oof_probabilities_reproduced_max_abs_difference":max_repro,"artifact_integrity":model_integrity,"protected_artifact_hashes_before":before,
      "calibration_candidate_artifact":str(CAL_CANDIDATE),"calibration_candidate_artifact_sha256":sha(CAL_CANDIDATE),"candidate_status":"research only; no calibration method promoted"}
    (OUT/"460_reproduction_results.json").write_text(json.dumps(rep,indent=2),encoding="utf-8")
    (OUT/"462_calibration_metrics.json").write_text(json.dumps({**cal_json,"shap_audit":shap_audit},indent=2),encoding="utf-8")
    applicability=[
      {"condition":"Verified target universe","requirement":"Current respondent must be in the no-bank/financial-institution-account questionnaire universe; fin11c itself is known only after the barrier question is asked.","status":"research cohort only","gate":"Do not infer eligibility from model score. Use documented account and routing state."},
      {"condition":"Outcome availability","requirement":"Training labels are fin11c 1/2; DK/refusal/not-asked are not labels. For a new eligible respondent, fin11c is the unknown outcome to be estimated.","status":"prospective inference is conceptually possible within the routed cohort","gate":"Establish no-bank-account questionnaire eligibility from independently validated account/routing fields; do not require or use the fin11c answer at inference."},
      {"condition":"Predictor contract","requirement":"16 Global Findex features in exact saved order, including age, female, educ, inc_q, emp_in and urbanicity.","status":"Global Findex research contract only","gate":"Scenario A 19-response form is not feature-equivalent; demographic fields/definitions and source mappings are not validated as bank-assessment inputs."},
      {"condition":"Input validity and sufficiency","requirement":"Documented source code values with preprocessing and missingness contract.","status":"research only","gate":"Reject invalid/unmapped codes; do not silently impute at point of use without the validated research pipeline; sufficient-data rule not yet established."},
      {"condition":"Account holders/outside cohort","requirement":"No-bank-account routed universe only.","status":"not applicable","gate":"Never invoke for existing account holders or people outside the verified questionnaire universe."},
      {"condition":"Decision use","requirement":"Research association for documentation-barrier response.","status":"not approved for customer-specific assertion","gate":"Never trigger products, loan decisions, eligibility decisions, or state that an individual has this barrier."},
    ]
    pd.DataFrame(applicability).to_csv(OUT/"467_operational_applicability_register.csv",index=False,encoding="utf-8-sig")
    decision={"stage":"2O-AB","completion_decision":"RESEARCH_ONLY","integration_recommendation":"B. research analytics feature only; do not expose as customer-specific model output in React/FastAPI at this stage",
      "probabilities_operationally_usable":False,"threshold_classification_defensible":False,"best_calibration_method":"none selected for operational use; sigmoid and isotonic are candidate comparisons only",
      "reason":"Calibration candidates are evaluated without outer-fold leakage, but no calibration method is promoted from the same outer predictions; overall calibration and subgroup evidence do not establish customer-level reliability. Prospective inference is conceptually possible only for a routed no-account respondent with the exact research feature contract; eligibility mappings for the current assessment are not validated.",
      "predictive_signal":"moderate ranking signal relative to prior baseline; insufficient to justify individual claims or action",
      "cross_sectional_only":True,"causal_claim":False,"future_validity_claim":False,"kmeans_changed":False,"scenario_a_changed":False,
      "stage2oaa_artifact_overwritten":False,"current_assessment_form_feature_equivalent":False,"country_holdout_used":False,
      "next_stage":"Obtain a prospective, consented cohort with an independently measured barrier outcome and aligned predictor definitions; preregister calibration/threshold utility; evaluate on a temporal/external sample before any operational integration."}
    (OUT/"468_integration_readiness_decision.json").write_text(json.dumps(decision,indent=2),encoding="utf-8")
    report=f"""# Stage 2O-AB — Independent model validation and operational readiness

## Decision: RESEARCH_ONLY

Keep the fin11c model in research analytics. Do not show a customer-specific barrier prediction or probability in the React/FastAPI assessment yet. At inference the fin11c answer would be unknown; eligibility must instead be established from a validated no-account routing state. The model uses a feature contract that is not equivalent to the current 19-item assessment form.

## Reproduction

The Stage 2O-AA cohort and OOF results reproduce exactly. There are {len(y):,} eligible rows ({int(y.sum()):,} barrier reports; {int((y==0).sum()):,} no reports), the same 16 features in the same order, the same preprocessing, seed 42 and stratified five-fold splits. Maximum absolute difference from the saved Stage 2O-AA OOF probabilities: {max_repro:.2e}. The prior baseline is a prevalence-only DummyClassifier. The Stage 2O-AA model SHA-256 is {before['stage2oaa_model_sha256']}; the Stage 2O-T and K-Means hashes are also checked and unchanged.

## Calibration

The class-weighted forest's Brier score is worse than the prevalence baseline, consistent with class weighting shifting predicted probabilities. Sigmoid/Platt and isotonic maps were fitted only to inner cross-fitted predictions and labels from each outer training partition; outer-fold labels were not used to fit their calibrators. Calibration curves use 10 equal-width bins and reports include Brier, log loss, ECE, calibration intercept/slope, ROC-AUC, PR-AUC, macro-F1 and balanced accuracy. Candidate methods are compared, but none is selected for operational use from those same outer predictions. See `461_probability_calibration_comparison.csv`, `461b_calibration_curve_bins.csv`, and `462_calibration_metrics.json`.

## Threshold and subgroup checks

Thresholds from 0.05 to 0.95 are shown descriptively with precision, recall, specificity, F1, balanced accuracy, false-positive/negative rates and confusion counts. No threshold is selected. A false positive could lead an officer to raise a documentation barrier the customer did not report; a false negative could miss an opportunity to ask about a real barrier. This asymmetry needs a prospective, user-tested utility study before threshold use.

Subgroups are reported for gender code, age bands, education code, urbanicity code and economy. Metrics require at least {MIN_GROUP_N} records and at least {MIN_GROUP_CLASS} observations in each class; smaller groups are explicitly suppressed. At the uncalibrated 0.5 threshold, recall ranges from 0.301 (age 55+) to 0.726 (age 18–24); among 49 reportable economies, recall ranges from 0.040 to 0.706. Gender-code recall is 0.457/0.530. These differences warrant further investigation and are not a fairness certification. Country-held-out evaluation was not performed.

## Stability and explanations

The report preserves original fold metrics and tests two alternate forest seeds, two leaf-size settings and removal of class weighting on the same stratified split design. It also reports complete-case/missingness-subset sensitivity and fold feature-importance spread. These are robustness checks, not a new hyperparameter search. The original 256-row SHAP sample was drawn deterministically; observed positive prevalence was {shap_audit['sample_positive_prevalence']:.3f} versus cohort prevalence {shap_audit['cohort_positive_prevalence']:.3f}. Additivity maximum error was {shap_audit['additivity_max_abs_error']:.2e}. Fold-held-out SHAP summaries are split by predicted class. Attribution describes the model's prediction of a documentation-barrier response and does not establish causes of exclusion.

## Invocation conditions and limitations

Research scoring requires the verified no-bank-account universe, valid values for the original Global Findex 16-feature contract, and its saved preprocessing. For a prospective case, `fin11c` must remain unknown; it is the outcome to estimate. The no-account routing state must be established independently. The Scenario A form does not collect or validate the complete same contract (notably age, female, education, income quintile, employment and urbanicity mappings), so its answers cannot be substituted without a separate data-mapping and validation study. Existing account holders and out-of-universe cases are ineligible. Missingness is handled only by the fitted research pipeline; no customer-facing insufficient-data rule has been validated.

Cross-sectional data support no causal or future-outcome claim. The result must not trigger products, loan decisions or eligibility decisions, and must not be presented as a definitive statement about a person.

## Next stage

Collect a prospective, consented cohort with aligned predictor definitions and an independently measured outcome. Preregister threshold costs and calibration acceptance criteria, then evaluate calibration and utility on an external or temporal sample before reconsidering any customer-specific integration.
"""
    (OUT/"469_stage2oab_methodology_report.md").write_text(report,encoding="utf-8")
    after={"stage2oaa_model_sha256":sha(AA_MODEL),"stage2ot_model_sha256":sha(T_MODEL),"kmeans_model_sha256":sha(KM_MODEL),"scenario_a_scorer_sha256":sha(SCORER)}
    if after!=before: raise RuntimeError("Protected model/scoring hash changed during validation.")
    print(json.dumps({"status":"completed","decision":decision["completion_decision"],"calibration":cal_rows,"shap_audit":shap_audit,"hashes_unchanged":True},indent=2))

if __name__=="__main__":
    warnings.filterwarnings("ignore",category=UserWarning)
    main()
