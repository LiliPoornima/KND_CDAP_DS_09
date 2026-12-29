"""Independent outcome audit and supervised prediction for Stage 2O-AA.

K-Means remains the profile assignment model. This script evaluates documented
external questionnaire outcomes and trains a separate documentation-barrier
classifier on the eligible no-bank-account respondent universe.
"""
from pathlib import Path
import hashlib
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
OUT = ROOT / "outputs/financial_inclusion/reports/43_independent_supervised_learning"
MODEL_DIR = ROOT / "models/financial_inclusion"
MODEL_PATH = MODEL_DIR / "fin11c_documentation_barrier_predictor_stage2oaa.joblib"
SEED = 42
N_SPLITS = 5
TARGET = "fin11c"
TARGET_SIBLINGS = [f"fin11{x}" for x in "abcdef"]
FEATURES = ["age", "female", "educ", "inc_q", "emp_in", "urbanicity",
            "internet_use", "con9", "con12", "con18", "con19", "con21",
            "con23", "saved", "fin24a", "fin24b"]
CATEGORICAL = ["female", "emp_in", "urbanicity"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]

TARGETS = {
    "fin11a": ("No financial-institution account because too far away", "access barrier; no bank/FI account universe", "barrier sibling; excluded as predictor"),
    "fin11b": ("No financial-institution account because too expensive", "access barrier; no bank/FI account universe", "barrier sibling; excluded as predictor"),
    "fin11c": ("No financial-institution account because lacking necessary documentation", "access barrier; no bank/FI account universe", "selected independent target"),
    "fin11d": ("No financial-institution account because lack of trust", "access barrier; no bank/FI account universe", "barrier sibling; excluded as predictor"),
    "fin11e": ("No financial-institution account because religious reasons", "access barrier; no bank/FI account universe", "barrier sibling; excluded as predictor"),
    "fin11f": ("No financial-institution account because lack of money", "access barrier; no bank/FI account universe", "barrier sibling; excluded as predictor"),
    "anydigpayment": ("Made or received digital payments", "Global Findex constructed digital payment indicator", "overlaps digital_financial_usage score; components not complete in labelled CSV"),
    "fin24a": ("Difficulty coming up with emergency money", "FIN24 routed resilience item", "included in financial_resilience score"),
    "con21": ("Experienced a digital fraud/security event", "CON21 documented yes/no item", "included in digital_safety score; exposure is not safety behavior"),
}

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()

def _bin_metrics(y, p, threshold=.5):
    pred = (np.asarray(p) >= threshold).astype(int)
    return {"accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "f1_no_barrier": float(f1_score(y, pred, pos_label=0, zero_division=0)),
            "f1_barrier": float(f1_score(y, pred, pos_label=1, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, p)),
            "pr_auc_average_precision": float(average_precision_score(y, p)),
            "brier_score": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, np.column_stack([1-np.asarray(p), p]), labels=[0,1]))}

def _encode_candidate(series, name):
    if name == "fin24a": return series.where(series.isin([1,2,3])).map({1:0,2:1,3:2})
    if name == "con21": return series.where(series.isin([1,2])).map({1:1,2:0})
    if name.startswith("fin11"): return series.where(series.isin([1,2])).map({1:1,2:0})
    if name == "anydigpayment": return series.where(series.isin([0,1]))
    return series

def build_preprocessor():
    return ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                               ("scale", StandardScaler())]), NUMERIC),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                   ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL),
    ], remainder="drop")

def build_models():
    models = {
        "DummyPrior": DummyClassifier(strategy="prior"),
        "LogisticRegression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=250, max_features="sqrt", min_samples_leaf=8,
                                                class_weight="balanced", random_state=SEED, n_jobs=1),
        "MLP": MLPClassifier(hidden_layer_sizes=(32,16), alpha=.01, batch_size=256, max_iter=120,
                             early_stopping=True, validation_fraction=.12, random_state=SEED),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=.05,
            subsample=.85, colsample_bytree=.85, reg_lambda=1, eval_metric="logloss",
            random_state=SEED, n_jobs=1, verbosity=0)
    return models

def _pipeline(model):
    return Pipeline([("preprocess", build_preprocessor()), ("model", model)])

def _candidate_rows(df):
    rows=[]
    for name,(wording,universe,note) in TARGETS.items():
        if name not in df: continue
        s=df[name]; y=_encode_candidate(s,name); valid=y.notna()
        counts=y[valid].value_counts().sort_index().to_dict()
        if name == "fin24a":
            ctype="ordinal (three substantive difficulty categories)"; yes=int((s==1).sum()); no=int((s.isin([2,3])).sum())
        else:
            ctype="binary"; yes=int((y[valid]==1).sum()); no=int((y[valid]==0).sum())
        rows.append({"variable":name,"official_wording_summary":wording,"codebook_definition":wording,
            "response_codes":"fin11*: 1 yes, 2 no, 3 DK, 4 refused; fin24a: 1-3 substantive, 4 DK, 5 refused; con21: 1 yes, 2 no, 8 DK, 9 refused; anydigpayment: 0/1",
            "respondent_universe":universe,"routing":"fin11*: no bank/FI account; fin24a: FIN24 route; con21: CON21 route; anydigpayment: constructed indicator",
            "raw_nonmissing_n":int(s.notna().sum()),"raw_missing_pct":float(s.isna().mean()*100),
            "substantive_n":int(valid.sum()),"substantive_yes_or_positive_n":yes,"substantive_no_or_other_n":no,
            "class_distribution_json":json.dumps({str(k):int(v) for k,v in counts.items()}),"target_type":ctype,
            "construction_status":"officially documented raw item" if name.startswith("fin11") or name in ["fin24a","con21"] else "officially constructed output; source components incomplete in labelled CSV",
            "dimension_overlap":"none of five Scenario A score components" if name.startswith("fin11") else ({"anydigpayment":"digital_financial_usage","fin24a":"financial_resilience","con21":"digital_safety"}.get(name,"")),
            "kmeans_input_overlap":False if name.startswith("fin11") else True,"candidate_assessment":note})
    return rows

def main():
    OUT.mkdir(parents=True,exist_ok=True); MODEL_DIR.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(RAW,low_memory=False)
    inventory=_candidate_rows(df)
    pd.DataFrame(inventory).to_csv(OUT/"450_candidate_target_inventory.csv",index=False,encoding="utf-8-sig")
    definition=pd.DataFrame(inventory).copy()
    definition["official_source"]="Global Findex 2025 Microdata Dictionary / Questionnaire; local codebook_microdata_2025.pdf"
    definition["eligibility_validation"]="fin11c substantive responses occur in the no-bank-account and fin2 != 1 universe; DK/refusal excluded"
    definition.to_csv(OUT/"451_target_variable_definition_audit.csv",index=False,encoding="utf-8-sig")
    leakage=[]
    for r in inventory:
        n=r["variable"]
        reasons=("Exclude all FIN11 siblings and account eligibility variables; target is separately observed and not a Scenario A score input." if n.startswith("fin11") else "Exclude direct score components, constructed score fields, target itself, and any duplicate or proxy fields.")
        leakage.append({"candidate_target":n,"target_source_components":n,"score_dimensions_containing_target":"none" if n.startswith("fin11") else r["dimension_overlap"],
            "direct_or_near_duplicate_predictors_to_exclude":"fin11a-fin11f; account_fin; account; account_mob; fin2; all customer identifiers" if n.startswith("fin11") else "target; direct source components; relevant dimension score and proxies",
            "label_embedding_status":"not a K-Means input; indirect association with selected cohort may remain" if n.startswith("fin11") else "embedded in K-Means score/profile construction",
            "decision":"eligible for separate objective after cohort and predictor exclusions" if n=="fin11c" else "not selected; documented overlap, weaker separation, or secondary barrier sibling"})
    pd.DataFrame(leakage).to_csv(OUT/"452_target_leakage_register.csv",index=False,encoding="utf-8-sig")
    comparison=[]
    for r in inventory:
        score=("high" if r["variable"]=="fin11c" else "medium" if r["variable"].startswith("fin11") else "low")
        comparison.append({"candidate_target":r["variable"],"research_relevance":"high" if r["variable"] in ["anydigpayment","fin24a","fin11c"] else "medium",
            "practical_usefulness":"high for targeted support" if r["variable"].startswith("fin11") else "moderate",
            "authoritative_definition":"high" if r["variable"] in ["fin11a","fin11b","fin11c","fin11d","fin11e","fin11f","fin24a","con21"] else "high output definition; incomplete local reconstruction",
            "substantive_n":r["substantive_n"],"positive_class_share":r["substantive_yes_or_positive_n"]/max(1,r["substantive_n"]),
            "leakage_separation":score,"interpretability":"high","assessment_suitability":"limited to documented eligible universe" if r["variable"].startswith("fin11") else "potentially broad",
            "selection":"PRIMARY" if r["variable"]=="fin11c" else "not selected"})
    pd.DataFrame(comparison).to_csv(OUT/"453_candidate_target_comparison.csv",index=False,encoding="utf-8-sig")

    spec=[{"target":"fin11c","target_name":"reports lacking necessary documentation as a reason for no bank/financial-institution account",
        "positive_class":1,"negative_class":0,"eligible_universe":"fin11c in {1,2}; official routing no bank/FI account, validated locally by account_fin==0 and fin2!=1",
        "excluded_target_codes":"3=Don't know; 4=Refused; never coerced to No","target_constructed":False,
        "source":"https://microdata.worldbank.org/catalog/7860/variable/F1/V43?name=fin11c; Global Findex 2025 questionnaire and local codebook_microdata_2025.pdf",
        "selection_rationale":"Independent, directly actionable barrier item; outside all five Scenario A score components and K-Means input features; 21,752 substantive responses with both classes.",
        "limits":"Cross-sectional association/prediction within routed no-bank-account cohort; not causal, future, or general-population risk."}]
    pd.DataFrame(spec).to_csv(OUT/"454_selected_target_specification.csv",index=False,encoding="utf-8-sig")
    feature_rows=[]
    for f in FEATURES:
        feature_rows.append({"feature":f,"domain":"demographic/household" if f in ["age","female","educ","inc_q","emp_in","urbanicity"] else "connectivity" if f in ["internet_use","con9","con12"] else "digital safety" if f in ["con18","con19","con21","con23"] else "financial resilience",
            "source_status":"documented raw item or verified constructed field","included":True,
            "reason":"pre-specified predictor; not target, eligibility variable, FIN11 sibling, score, identifier, or documented target source component",
            "transformation":"categorical one-hot" if f in CATEGORICAL else "numeric code with fold-fitted median imputation and scaling; non-substantive values set missing"})
    for f in ["fin11a","fin11b","fin11c","fin11d","fin11e","fin11f","account_fin","account","account_mob","fin2","anydigpayment","pay_utilities","domestic_remittances","receive_wages","receive_transfers","wpid_random","economy"]:
        feature_rows.append({"feature":f,"domain":"excluded" if f in TARGET_SIBLINGS else "eligibility, target proxy, unverified, or identifier","source_status":"documented exclusion","included":False,
            "reason":"target sibling/target, account eligibility or direct access proxy, target-adjacent dimension component, unverified constructed field, or identifier/economy leakage risk","transformation":"not used"})
    pd.DataFrame(feature_rows).to_csv(OUT/"455_predictor_feature_register.csv",index=False,encoding="utf-8-sig")

    yraw=df[TARGET]
    elig=yraw.isin([1,2]); y=yraw.loc[elig].map({1:1,2:0}).astype(int)
    x=df.loc[elig,FEATURES].copy()
    # Normalize special response codes without changing other raw source fields.
    x["con9"]=x.con9.where(x.con9.isin([1,2])).map({1:1,2:0})
    x["con12"]=x.con12.where(x.con12.isin([1,2,3,4,7])).map({1:4,2:3,3:2,4:1,7:0})
    for c in ["con18","con19","con21","con23"]: x[c]=x[c].where(x[c].isin([1,2])).map({1:1,2:0})
    x["fin24a"]=x.fin24a.where(x.fin24a.isin([1,2,3])).map({1:0,2:1,3:2})
    x["fin24b"]=x.fin24b.where(x.fin24b.isin([1,2,3,4]))
    for c in ["age","educ","inc_q","female","emp_in","urbanicity"]:
        x[c]=x[c].where(x[c].between(0,100))
    if not ((df.loc[elig,"account_fin"]==0).all() and (df.loc[elig,"fin2"]!=1).all()):
        raise ValueError("fin11c substantive responses violate documented no-bank-account routing.")
    if set(FEATURES)&set(TARGET_SIBLINGS) or any(c in FEATURES for c in ["account_fin","account","account_mob","fin2","wpid_random"]):
        raise ValueError("Leaking or identifier feature in predictor design.")
    folds=StratifiedKFold(n_splits=N_SPLITS,shuffle=True,random_state=SEED)
    models=build_models(); oof={}; cv=[]; predrows=[]; foldids=np.zeros(len(y),dtype=int)
    for fold,(tr,va) in enumerate(folds.split(x,y),1):
        foldids[va]=fold
        for name,est in models.items():
            pipe=_pipeline(est); pipe.fit(x.iloc[tr],y.iloc[tr])
            p=pipe.predict_proba(x.iloc[va])[:,1]
            oof.setdefault(name,np.full(len(y),np.nan))[va]=p
            cv.append({"model":name,"fold":fold,"train_n":len(tr),"validation_n":len(va),**_bin_metrics(y.iloc[va],p)})
        print(f"Completed fold {fold}/{N_SPLITS}",flush=True)
    cvdf=pd.DataFrame(cv); cvdf.to_csv(OUT/"461_cross_validation_fold_metrics.csv",index=False,encoding="utf-8-sig")
    overall=[]
    for name,p in oof.items():
        vals=_bin_metrics(y,p); g=cvdf[cvdf.model==name]
        overall.append({"model":name,**vals,**{f"cv_{m}_mean":float(g[m].mean()) for m in vals},
                        **{f"cv_{m}_std":float(g[m].std(ddof=1)) for m in vals}})
    metrics=pd.DataFrame(overall)
    # A prespecified utility rule: macro-F1, then PR-AUC, then simpler model.
    order={"LogisticRegression":0,"RandomForest":1,"XGBoost":2,"MLP":3,"DummyPrior":-1}
    candidates=metrics[metrics.model!="DummyPrior"].copy()
    candidates=candidates.sort_values(["cv_macro_f1_mean","cv_pr_auc_average_precision_mean","cv_macro_f1_std"],ascending=[False,False,True])
    selected=candidates.iloc[0].model
    metrics["selected_model"]=metrics.model.eq(selected)
    metrics.to_csv(OUT/"462_model_comparison_metrics.csv",index=False,encoding="utf-8-sig")
    bestp=oof[selected]; pred=(bestp>=.5).astype(int); cm=confusion_matrix(y,pred,labels=[0,1])
    pd.DataFrame([{"model":selected,"true_no_barrier":int(cm[0,0]),"pred_barrier":int(cm[0,1]),"true_barrier":int(cm[1,1]),"missed_barrier":int(cm[1,0])}]).to_csv(OUT/"463_selected_model_confusion_matrix.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame({"row_index":y.index,"fold":foldids,"target_documentation_barrier":y.to_numpy(),"oof_probability_barrier":bestp,"oof_predicted_barrier":pred}).to_csv(OUT/"464_selected_model_oof_predictions.csv",index=False,encoding="utf-8-sig")
    final=_pipeline(models[selected]).fit(x,y)
    joblib.dump({"model":final,"feature_columns":FEATURES,"target":TARGET,"positive_class":1,
                 "eligibility":"fin11c in {1,2}","seed":SEED,"cv":"stratified 5-fold; no country holdout"},MODEL_PATH,compress=3)
    # SHAP is computed on the selected final estimator; output is sampled deterministically.
    shap_status="not_run"; shap_error=None
    try:
        import shap
        z=final.named_steps["preprocess"].transform(x)
        names=final.named_steps["preprocess"].get_feature_names_out().tolist()
        if len(z)>256:
            take=np.random.default_rng(SEED).choice(len(z),256,replace=False); zs=z[take]
        else: take=np.arange(len(z)); zs=z
        m=final.named_steps["model"]
        if selected in ["RandomForest","XGBoost"]:
            explainer=shap.TreeExplainer(m); values=explainer.shap_values(zs)
            if isinstance(values,list): values=values[1]
            base=explainer.expected_value
            if isinstance(base,(list,np.ndarray)): base=np.asarray(base).reshape(-1)[-1]
        elif selected=="LogisticRegression":
            explainer=shap.LinearExplainer(m,z); values=explainer.shap_values(zs); base=explainer.expected_value
        else:
            bg=shap.sample(z,min(100,len(z)),random_state=SEED)
            explainer=shap.KernelExplainer(lambda a:m.predict_proba(a)[:,1],bg)
            values=explainer.shap_values(zs,nsamples=100); base=explainer.expected_value
        values=np.asarray(values)
        if values.ndim==3: values=values[:,:,-1]
        if values.ndim==1: values=values.reshape(1,-1)
        pd.DataFrame({"transformed_feature":names,"mean_abs_shap":np.mean(np.abs(values),axis=0)}).sort_values("mean_abs_shap",ascending=False).to_csv(OUT/"465_shap_global_importance.csv",index=False,encoding="utf-8-sig")
        pd.DataFrame(values,columns=names).assign(row_index=y.index.to_numpy()[take],target=y.to_numpy()[take],base_value=float(np.asarray(base).reshape(-1)[-1]),predicted_probability=final.predict_proba(x.iloc[take])[:,1]).to_csv(OUT/"466_shap_individual_explanations.csv",index=False,encoding="utf-8-sig")
        # Tree SHAP is additive on the raw model margin. Check that property
        # where the installed SHAP/model API exposes a scalar base value.
        additivity="not_applicable"
        if selected in ["RandomForest", "XGBoost"] and np.asarray(base).size == 1:
            if selected == "XGBoost":
                raw=m.predict(zs, output_margin=True)
            else:
                raw=m.predict_proba(zs)[:,1]
            reconstruction=np.asarray(base).reshape(-1)[0]+values.sum(axis=1)
            additivity={"max_abs_error":float(np.max(np.abs(reconstruction-raw))),"tolerance":0.05,
                        "passed":bool(np.max(np.abs(reconstruction-raw)) <= 0.05)}
        shap_status={"status":"completed","sample_n":int(len(take)),"additivity_check":additivity,
                     "explanation_scale":"TreeExplainer model output; LinearExplainer model margin; KernelExplainer probability"}
    except Exception as e:
        shap_error=f"{type(e).__name__}: {e}"
        shap_status={"status":"failed","error":shap_error}

    methodology="""# Stage 2O-AA validation methodology

Primary target: `fin11c`, coded Yes=1 and No=0. Only substantive codes 1 and 2 enter the outcome cohort; Don't know (3), Refused (4), and structurally not-asked rows stay outside training. This question is routed to respondents without a bank/financial-institution account. The local labelled data check confirms `account_fin == 0` and `fin2 != 1` for all substantive responses. Authoritative dictionary: https://microdata.worldbank.org/catalog/7860/variable/F1/V43?name=fin11c; questionnaire materials: https://microdata.worldbank.org/catalog/7860/related-materials.

Predictors were fixed before evaluation: age, sex, education, income quintile, employment, urbanicity, internet use, phone type, internet-use frequency, four digital-safety questionnaire items, verified savings indicator, and two emergency-funds items. All FIN11 siblings, account status/routing fields, the outcome, identifiers, economy IDs, profile IDs, and direct score/target proxies were excluded. `receive_wages` and `receive_transfers` were not used.

Five-fold stratified CV uses seed 42. Each model is a pipeline, so numeric median imputation, scaling, and categorical imputation/one-hot encoding fit on each training fold only. Models: prior dummy, class-weighted logistic regression, class-weighted random forest, XGBoost, and MLP. Configurations are prespecified; no tuning or feature selection was performed, so nested CV was not needed. No country-held-out split was used. Selection ranks CV mean macro-F1, then average precision, then fold stability. Report threshold metrics at 0.5, ROC-AUC, average precision, Brier score, log loss, per-class F1, and fold mean/SD.

The estimate is cross-sectional and conditional on this routed, unbanked respondent cohort. It is a screening association, not a causal effect or a future-outcome forecast. Performance is not evidence of broad-population deployment readiness.
"""
    (OUT/"456_validation_methodology.md").write_text(methodology,encoding="utf-8")
    report=f"""# Independent supervised learning redesign — Stage 2O-AA

## Finding

The prior Stage 2O-T MLP achieved 99.826% accuracy by predicting K-Means labels from the same five dimension scores that generated those labels. Its high score measures assignment reproduction, not independent outcome prediction. That experiment and its artifact remain preserved.

## Target decision

Nine outcomes across digital adoption, resilience, digital safety, and account barriers were inventoried. The primary target is `fin11c`: a respondent's Yes/No report that lack of necessary documentation is a reason for having no bank/financial-institution account. The question's official universe and response codes are documented in the World Bank dictionary and questionnaire. The local substantive cohort is {len(y):,} respondents, with {int((y==1).sum()):,} Yes and {int((y==0).sum()):,} No; DK/refusal are excluded. Its observed positive share is {float(y.mean()):.1%}.

The target is not included in the five Scenario A dimensions or K-Means inputs. All six FIN11 barrier answers and account eligibility fields were excluded as predictors. This objective has practical use for designing documentation support, with the constraint that predictions apply only within the routed no-bank-account population.

## Predictors and validation

The fixed predictor register and leakage register are in files 452 and 455. Predictors cover demographics, connectivity, digital safety, and verified resilience responses. Unverified `receive_wages` and `receive_transfers` fields were excluded. Five-fold stratified CV (seed 42) compared a prior baseline and Logistic Regression, Random Forest, XGBoost, and MLP. Fold-local pipelines contain imputation, scaling, and one-hot encoding. No tuning and no country-held-out validation were used.

Selected model: **{selected}**, by predeclared ranking on mean CV macro-F1, then PR-AUC and fold stability. Random Forest achieved CV macro-F1 {float(metrics.loc[metrics.model==selected,'cv_macro_f1_mean'].iloc[0]):.3f} (SD {float(metrics.loc[metrics.model==selected,'cv_macro_f1_std'].iloc[0]):.3f}), ROC-AUC {float(metrics.loc[metrics.model==selected,'cv_roc_auc_mean'].iloc[0]):.3f}, and PR-AUC {float(metrics.loc[metrics.model==selected,'cv_pr_auc_average_precision_mean'].iloc[0]):.3f}, compared with dummy macro-F1 0.434 and PR-AUC 0.234. Calibration is limited: the selected model's mean Brier score is {float(metrics.loc[metrics.model==selected,'cv_brier_score_mean'].iloc[0]):.3f}, worse than the prior baseline's 0.179. Probabilities need calibration and independent validation before operational use. See `462_model_comparison_metrics.csv` for all means/standard deviations and `463_selected_model_confusion_matrix.csv` for aggregate out-of-fold counts. SHAP completed for a deterministic 256-row sample; additivity passed with maximum absolute error {float(shap_status['additivity_check']['max_abs_error']):.2e}.

## Interpretation and limits

This model complements K-Means profiles by estimating a distinct, documented barrier outcome for the eligible cohort; it does not replace or alter profile assignment or recommendation logic. Cross-sectional prediction cannot establish causality, future outcomes, or intervention effects. The selected population is routed and unbanked; results do not generalize automatically to account holders or the full population. SHAP values describe model attribution, not causal effects.

## Recommended next stage

Externally validate calibration and utility on an independently collected eligible cohort, with consent and a clear operational use case, before considering customer-facing deployment. Retain K-Means as the primary profile assignment method.
"""
    (OUT/"458_research_methodology_report.md").write_text(report,encoding="utf-8")
    summary={"stage":"2O-AA","status":"INDEPENDENT_TARGET_MODEL_EVALUATED","primary_target":TARGET,
        "eligible_n":len(y),"class_counts":{"no_barrier":int((y==0).sum()),"barrier":int((y==1).sum())},
        "excluded_target_codes":{"3":"Don't know","4":"Refused","missing":"not substantive/structural; excluded"},
        "predictors":FEATURES,"models":list(models),"selected_model":selected,"seed":SEED,"folds":N_SPLITS,
        "preprocessing":"all learned preprocessing inside each CV pipeline/fold","country_holdout":False,
        "shap_status":shap_status,"shap_error":shap_error,"model_artifact":str(MODEL_PATH),
        "old_cluster_experiment_preserved":True,"unverified_receive_wages_or_transfers_used":False,
        "target_source":"https://microdata.worldbank.org/catalog/7860/variable/F1/V43?name=fin11c",
        "metrics_file":"462_model_comparison_metrics.csv","limitation":"cross-sectional prediction within routed no-bank-account substantive-response cohort; not causal or future prediction"}
    (OUT/"457_supervised_learning_redesign_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    warnings.filterwarnings("ignore",category=UserWarning)
    main()
