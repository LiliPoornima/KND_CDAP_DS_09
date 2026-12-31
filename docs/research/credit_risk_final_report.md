# Component 1: Credit Risk Research Report

**Title:** Fairness-stable and explainable behavioural-data credit scoring for thin-file borrowers
**Status:** Main study completed on Home Credit 2024 (Credit Risk Model Stability), with model settings tuned on this dataset.
**Branch:** `feature/c1-data-loader`
**Interpretation:** Dataset-specific research evidence. This is not a production lending model or a validation for any country.

## Executive summary

Credit models for borrowers with little credit history are usually judged on accuracy alone, and across all applicants at once. This study adds five types of behavioural data one at a time. For each type it measures four things separately for **thin-file borrowers**, defined as applicants with **no credit bureau record**: prediction, calibration, fairness and SHAP explanation stability.

The data is Home Credit 2024: 1,526,659 loan applications from one consumer lender, 2019 to 2020. The models are trained on earlier weeks and tested on 291,646 later applicants, of whom 10,526 (3.6%) are thin-file.

- **Behavioural data helps borrowers who already have records, not thin-file borrowers.** With LightGBM, adding all five data types raised ROC-AUC by 0.096 (95% CI 0.091–0.100) for borrowers with a bureau record. For thin-file borrowers the gain was 0.015 (−0.003 to 0.033). Three of the four models show no clear gain for thin-file borrowers.
- **The reason is simple: most thin-file borrowers have no other records either.** 70% of thin-file test applicants have no record of any of the four other types. Only 18% have previous applications, 14% tax-registry records, 4.5% instalment records and 1% deposits or cards.
- **Only previous applications help thin-file borrowers, and only a little** (+0.012, 0.001–0.024). For borrowers with a bureau record, bureau records (+0.085), previous applications (+0.054) and instalment payments (+0.054) all help clearly.
- **Behavioural data makes thin-file borrowers who repaid more likely to be wrongly flagged.** With application details only, thin-file borrowers who repaid were flagged 12 points *less* often than others. With all behavioural data, LightGBM flagged them 8 points *more* often: 32.3% against 24.7%. The change was +19 points (18–20). Having no record becomes a risk signal.
- **Calibration is good within groups but drifts over time.** Thin-file calibration error (ECE) was 0.010 or less for every model. But all models predict slightly too much risk for the test period (by about 1.3 points for borrowers with a record), because payment difficulty fell from 4.5% in the validation weeks to 2.7% in the test weeks.
- **Explanations are stable.** Feature rankings agreed closely across five retrained models (rank correlation 0.91–0.99). With all data, the top 10 reasons overlapped 0.89 for thin-file borrowers and 0.81 for others.
- **A working tool for bank officers.** The Home page scores an applicant with and without behavioural data, gives a loan suggestion with reasons, and marks each reason as stable or as "check by hand".

## Research gap and novelty

Studies of alternative or behavioural data for thin-file borrowers usually:

1. report accuracy for all applicants together, so it is not clear whether thin-file borrowers gain;
2. add all extra data at once, so it is not clear which type helps;
3. check fairness and calibration, if at all, for the whole population;
4. show SHAP reasons without testing whether they would survive retraining;
5. split the data at random, so the test does not show what happens on later applicants.

**Gap:** no study tests each type of behavioural data one at a time and measures prediction, calibration, fairness and explanation stability **for thin-file borrowers separately**, on a split by time, in the same experiment.

**Novelty:** one experiment that does this for five behavioural data types and four models, with paired bootstrap intervals for every change. It is then turned into an officer tool that shows, for each reason, how stable it is. SHAP, fairness metrics, calibration and the models are not new; the combination, the thin-file focus and the time-based test are.

### Research questions

| RQ | Question | Answer in brief |
|---|---|---|
| RQ1 | Does behavioural data improve prediction for thin-file borrowers? | Hardly: +0.015 ROC-AUC (not significant) for LightGBM, against +0.096 for others |
| RQ2 | Which data type helps most? | For thin-file borrowers, only previous applications, and only a little (+0.012) |
| RQ3 | Are thin-file risk estimates calibrated? | Yes within the test period (ECE ≤ 0.010), but all models overestimate after the default rate fell |
| RQ4 | Is the model fair to thin-file borrowers and across age and gender? | Behavioural data raises the wrongly flagged rate for thin-file borrowers by 13–19 points (three models) and widens age gaps |
| RQ5 | Are SHAP reasons stable for thin-file borrowers? | Yes: rank correlation 0.91–0.99 |
| RQ6 | Which model gives the best balance? | No model is best on every check; LightGBM and XGBoost predict best, Random Forest is fairest to thin-file borrowers |

### Choice of dataset

Home Credit 2024 (Kaggle "Home Credit – Credit Risk Model Stability") is the main dataset. It was chosen over Home Credit Default Risk (2018) because:

- it has tax-registry and bank-account records, which are closer to the data a lender can get for someone with no credit history;
- it has no external credit scores, which in 2018 blurred what "thin-file" means;
- it records the week of each application, so models can be tested on later applicants;
- it is larger: 1.5 million applications.

The 2018 code and results remain in the repository (`backend/src/credit_risk/home_credit/`, `outputs/credit_risk/home_credit/`) but are not used. Give Me Some Credit, Taiwan Default of Credit Card Clients and a Bondora cross-country study were analysed earlier and removed; they remain in the Git history.

## Data and design

| Item | Choice |
|---|---|
| Applications | 1,526,659 from January 2019 to October 2020; 3.14% with payment difficulty |
| Split by time | Train weeks 32–52 (516,598, 3.43%); validation weeks 53–60 (146,177, 4.53%); test weeks 61–91 (291,646, 2.66%) |
| Dropped | Weeks 0–31 (572,238 applications): bureau data was collected incompletely then, and payment fields start in week 32 |
| Thin-file | No credit bureau record: 10,526 test applicants (3.6%), 3.0% with payment difficulty against 2.65% for others |
| Application only | 16 main fields from the application form |
| Conventional | 68 application details, with no behavioural data |
| Full | 268 features: conventional plus 200 behavioural features |
| Data types | Credit bureau records (58), previous applications (50), instalment payments (73), tax registry (9), bank accounts (10) |
| Models | LightGBM on 13 feature sets; Logistic Regression, Random Forest and XGBoost on application only, conventional and full |

Behavioural data is aggregated using only information known at the decision date; records dated after the decision are removed. Each data type has a has-record flag. Counts and totals are 0 when there is no record; other values are missing.

Two data problems were found and fixed:

- **Tax registry:** the dataset has three tax sources that cover different periods. Source C covers weeks 0–40, source B only weeks 62–91 (test only, on a different scale). Mixing them made tax data look harmful (−0.027 thin-file ROC-AUC). Only source A (weeks 34–91) is used.
- **Bank accounts:** one account table starts in week 54, after training ends, so it is not used.

Each model is fitted with early stopping on validation log loss and then corrected with Platt calibration on validation data. Model settings were chosen by validation ROC-AUC from 42 candidates across the four models (`outputs/credit_risk/home_credit_2024/tuning/`). Test applicants were not used for tuning.

Fairness uses one threshold per model, set to flag 30% of validation applicants. Because payment difficulty is lower in the test weeks, this flags 24–27% of test applicants.

Intervals are 95% and come from 1,000 paired bootstrap resamples of the test applicants (seed 42), stratified by outcome and borrower type. The resamples are the same for every model, so each difference is paired. There is no correction for multiple comparisons.

Groups need at least 30 rows. Age has six bands, and gender compares women (63%) and men.

Explanations come from 5 refits on different 70% samples of the training data. Each refit explains the same 1,000 thin-file and 1,000 other test applicants with LightGBM SHAP values. Every pair of refits is compared.

## RQ1 — Does behavioural data help thin-file borrowers?

ROC-AUC on the test applicants, with the change from conventional to full and its 95% interval:

| Model | Thin-file: conventional | Thin-file: full | Change, thin-file | Change, with bureau record |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.709 | 0.744 | +0.035 (0.019–0.052) | +0.114 (0.109–0.119) |
| Random Forest | 0.753 | 0.755 | +0.002 (−0.016 to 0.021) | +0.089 (0.084–0.094) |
| XGBoost | 0.751 | 0.763 | +0.012 (−0.007 to 0.030) | +0.096 (0.092–0.101) |
| LightGBM | 0.747 | 0.763 | +0.015 (−0.003 to 0.033) | +0.096 (0.091–0.100) |

With all features, LightGBM reached 0.852 for all applicants and 0.855 for those with a bureau record, but 0.763 for thin-file borrowers. With application details only, it reached 0.725 for thin-file borrowers and 0.673 for others.

Application details already rank thin-file borrowers about as well as others. Behavioural data then lifts the others by about 0.10 and thin-file borrowers by about 0.01. So **behavioural data widens the accuracy gap** between the two groups. These results show predictive value; they do not show causes.

## RQ2 — Which data type helps most?

LightGBM. "Added" means the type is added on its own to the conventional set. "Removed" means it is taken out of the full set. The values are changes in ROC-AUC, with an asterisk where the 95% interval excludes zero.

| Data type | Added: thin-file | Added: with bureau record | Removed: thin-file | Removed: with bureau record |
|---|---:|---:|---:|---:|
| Credit bureau records | −0.007 | +0.085* | +0.005 | −0.032* |
| Previous applications | +0.012* | +0.054* | −0.006* | −0.002* |
| Instalment payments | +0.004 | +0.054* | −0.001 | −0.004* |
| Tax registry | +0.004 | −0.001 | −0.002 | +0.002* |
| Bank accounts | −0.000 | +0.000 | +0.001 | −0.000 |

- **Previous applications are the only type that helps thin-file borrowers.** Added alone: +0.012 (0.001–0.024); removed from the full set: −0.006 (−0.012 to −0.001). Both intervals only just exclude zero.
- **Credit bureau records help only borrowers who have them.** For thin-file borrowers they only say that the record is empty.
- **Tax-registry and bank-account data add nothing measurable** for either group. Few applicants have them in the test weeks.
- **The types overlap.** For borrowers with a record, removing any one type loses little except bureau records.

Records that thin-file and other test applicants have:

| Data type | Thin-file | With bureau record |
|---|---:|---:|
| Previous applications | 18.0% | 87.7% |
| Instalment payments | 4.5% | 79.9% |
| Tax registry | 13.7% | 15.9% |
| Bank accounts | 1.0% | 8.7% |
| None of these four | 70.3% | — |

This is the main reason for the RQ1 result: most thin-file borrowers are also new to the lender, so there is little behavioural data to add.

## RQ3 — Are thin-file estimates calibrated?

All features, after Platt calibration on validation data:

| Model | ECE, thin-file | ECE, with bureau record | Brier, thin-file | Mean predicted minus observed, thin-file | Same, with bureau record |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.007 | 0.013 | 0.0282 | +0.004 | +0.013 |
| Random Forest | 0.004 | 0.014 | 0.0280 | −0.004 | +0.014 |
| XGBoost | 0.006 | 0.012 | 0.0276 | +0.004 | +0.012 |
| LightGBM | 0.010 | 0.013 | 0.0278 | +0.010 | +0.013 |

- **All models overestimate risk in the test weeks.** They were calibrated on weeks 53–60, when 4.5% had payment difficulty; in weeks 61–91 only 2.7% did. This is drift over time, which a random split would hide.
- **For thin-file borrowers, behavioural data made calibration slightly worse.** With conventional features, the thin-file bias was close to zero for every model. With all features, LightGBM thin-file ECE rose by 0.009 (0.007–0.011), and XGBoost and Logistic Regression rose by 0.004–0.005.

The reliability bins for each model and borrower type are in `calibration_by_group.csv` and on the "How reliable is it?" tab.

## RQ4 — Is it fair to thin-file borrowers?

All features, one threshold per model as described above. The table gives false-positive rates: the share of borrowers who repaid and were still flagged. A negative gap means thin-file borrowers are flagged less often.

| Model | Thin-file | With bureau record | Thin-file gap | Gap with conventional features | Change in gap (95% CI) | Age gap, thin-file | Gender gap, thin-file |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.233 | 0.232 | +0.001 | −0.133 | +0.134 (0.127–0.141) | 0.372 | 0.117 |
| Random Forest | 0.135 | 0.242 | −0.108 | −0.137 | +0.030 (0.023–0.036) | 0.187 | 0.036 |
| XGBoost | 0.258 | 0.233 | +0.025 | −0.135 | +0.160 (0.152–0.168) | 0.431 | 0.149 |
| LightGBM | 0.323 | 0.247 | +0.075 | −0.116 | +0.192 (0.183–0.200) | 0.515 | 0.179 |

- **Without behavioural data, thin-file borrowers are flagged less often** than others (gaps of −12 to −14 points).
- **With behavioural data, they are flagged as often or more often.** For three models the gap moved by about +13 to +19 points. Random Forest moved only +3 points.
- **Credit bureau records cause most of this.** Added alone to LightGBM, they widened the gap by +8.0 points (7.4–8.5) and tax data by +5.1 (4.4–5.7). Instalments added +1.2 points and previous applications +0.5, and bank accounts narrowed it by −0.5 (−0.8 to −0.2).
- **Why:** once the model sees bureau data, "no bureau record" becomes a feature, and it is linked with higher risk. Thin-file borrowers who repaid are then flagged because of a missing record, not because of anything they did.
- **Age gaps widen too.** Within thin-file borrowers, the LightGBM age gap rose by +31 points (29–34) to 0.52.

This is a partial audit. The dataset has no race or ethnicity field, and the gaps are measured differences, not causes.

## RQ5 — Are SHAP reasons stable?

LightGBM, averaged over 10 pairs of refits. Top-10 overlap is the Jaccard overlap of the 10 features with the largest mean absolute SHAP value.

| Feature set | Rank correlation, thin-file | Top-10 overlap, thin-file | Rank correlation, others | Top-10 overlap, others |
|---|---:|---:|---:|---:|
| Application only | 0.986 | 1.00 | 0.991 | 0.93 |
| Conventional | 0.973 | 0.89 | 0.981 | 0.93 |
| + credit bureau records | 0.961 | 0.87 | 0.982 | 0.87 |
| + previous applications | 0.960 | 0.75 | 0.980 | 0.86 |
| + instalment payments | 0.913 | 0.87 | 0.967 | 0.87 |
| + tax registry | 0.973 | 0.86 | 0.978 | 1.00 |
| + bank accounts | 0.979 | 0.87 | 0.982 | 0.93 |
| Full | 0.932 | 0.89 | 0.971 | 0.81 |

- **The rankings are stable**: every correlation is 0.91 or higher.
- **Instalment payments make thin-file rankings least stable** (0.913), because few thin-file borrowers have them and their 73 features are close to one another.
- **The officer tool makes this visible.** Each reason is counted across the 5 refits for that applicant. A reason is labelled *Stable* (5 of 5), *Mostly stable* (3–4) or *Check by hand* (2 or fewer). These cut-offs are our own choice, not a standard.

Share of total SHAP importance by data type, LightGBM with all features:

| Data type | Thin-file | With bureau record |
|---|---:|---:|
| Application details | 33.1% | 25.3% |
| Credit bureau records | 27.1% | 31.5% |
| Tax registry | 16.5% | 9.0% |
| Previous applications | 11.5% | 14.2% |
| Instalment payments | 11.4% | 19.7% |
| Bank accounts | 0.4% | 0.4% |

For thin-file borrowers, bureau features still carry 27% of the importance, even though these borrowers have no bureau record. The model is using the *absence* of the record. This matches the fairness result in RQ4.

## RQ6 — Which model gives the best balance?

All features:

| Model | ROC-AUC | Thin-file ROC-AUC | Thin-file ECE | Thin-file gap in false-positive rate | Thin-file age gap |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.830 | 0.744 | 0.007 | +0.001 | 0.372 |
| Random Forest | 0.831 | 0.755 | **0.004** | **−0.108** | **0.187** |
| XGBoost | **0.852** | **0.763** | 0.006 | +0.025 | 0.431 |
| LightGBM | **0.852** | **0.763** | 0.010 | +0.075 | 0.515 |

LightGBM and XGBoost predict best overall. For thin-file borrowers, Random Forest is slightly less accurate (0.755 against 0.763), but it is best calibrated and has the smallest fairness gaps. **There is a trade-off between overall prediction and fairness to thin-file borrowers.** No model is best on every check. LightGBM is used in the tool because it is tied for the best prediction and has exact SHAP values.

## The officer tool (Home page → Credit Risk)

The tool fits two LightGBM models on the same applicants:

- **Application only:** 16 fields.
- **With past records:** the 16 fields, 13 behavioural inputs and 5 has-record flags.

The officer enters the application and, optionally, each type of record. A type's inputs appear only when it is ticked. A type that is not ticked is sent as "no record", in the same way as in the training data. Probabilities are calibrated on validation data. The Higher level starts at 5% and the Average level at 3.5%.

| Test applicants | Application only: ROC-AUC | With past records: ROC-AUC | With past records: ECE |
|---|---:|---:|---:|
| All | 0.675 | 0.816 | 0.015 |
| Thin-file | 0.724 | 0.760 | 0.008 |
| With bureau record | 0.673 | 0.819 | 0.016 |

With past records, recorded payment difficulty by level was:

| Level | All applicants | Rate | Thin-file applicants | Rate |
|---|---:|---:|---:|---:|
| Lower | 189,203 | 0.8% | 6,905 | 1.2% |
| Average | 26,703 | 2.5% | 1,272 | 3.7% |
| Higher | 75,740 | 7.4% | 2,349 | 7.8% |

The tool shows:

- the risk with and without past records;
- the main reasons, each with its data type and its stability label;
- what change would lower the risk;
- checks to make, and a loan suggestion.

The suggestion rules:

- **Give the loan:** the risk is not Higher and there are no warnings.
- **Check first:** the risk is Higher, or there is any warning.
- **Don't give this loan as requested:** the risk is Higher and there is a serious warning.

Serious warnings are instalments of 30% of monthly income or more, including entered debts, and entered missed payments. Other warnings are:

- no past records entered;
- a main reason marked *Check by hand*;
- an estimate of 20% or more, which is rare in testing;
- unusual amounts.

The officer always decides. The tool does not approve or reject loans.

## Limits

- **Behavioural data, not alternative data.** The dataset has no mobile-money, telecom or utility records. Tax and bank data are the closest, and few applicants have them.
- **Few thin-file defaults.** Only 316 thin-file test applicants had payment difficulty, so thin-file intervals are wide (about ±0.02 ROC-AUC).
- **Drift over time.** The default rate fell from 4.5% to 2.7% between validation and test, so every model overestimates risk in the test weeks. Recalibrating on recent data would be needed in practice.
- **Data dropped or not used.** Weeks 0–31, tax sources B and C, and one bank-account table are not used, because of incomplete or period-limited collection.
- **Masked fields.** Some fields, such as education, are hidden in the dataset and cannot be entered in the form.
- **One lender, no stated country.** The dataset does not state its geography, and nothing here has been validated for borrowers in any particular country.
- **Test applicants are reused.** The same test rows serve every comparison, and there is no correction for multiple comparisons. Treat each interval as evidence for that comparison only.
- **Stability is for row resampling only.** SHAP describes what the model uses, not what causes a borrower to miss payments.
- **The fairness audit is partial.** It covers only age and gender at one threshold per model.

## Earlier work on Home Credit 2018

The study was first run on Home Credit Default Risk (2018), with a random split and external credit scores in the conventional set. There, behavioural data raised thin-file ROC-AUC by 0.028 (LightGBM, 0.018–0.037). Previous applications helped thin-file borrowers (+0.010), and bureau records gave them no gain (+0.001) while widening their false-positive gap (+0.009). The two results are not directly comparable: in 2018, 94% of thin-file applicants had applied to the lender before, while in 2024 only 18% had. The 2018 code and results remain in `outputs/credit_risk/home_credit/` for reference.

## Sources and reproducibility

- Data: [Kaggle Home Credit – Credit Risk Model Stability](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability). Put the archive in `data/credit_risk/home_credit_2024/raw/`; it is not committed.
- Data pipeline: `python -m backend.src.credit_risk.home_credit_2024.data_loader`. It writes the processed splits to `data/credit_risk/home_credit_2024/processed/` and the feature dictionary to `outputs/credit_risk/home_credit_2024/feature_dictionary.csv`.
- Main study: `python -m backend.src.credit_risk.experiments.cr_behaviour_ablation`. It writes `outputs/credit_risk/home_credit_2024/behaviour_ablation/`: metrics, intervals, paired differences, fairness and calibration by group, explanation stability and SHAP importance. The full run takes about four hours.
- Officer tool models: `python -m backend.src.credit_risk.experiments.cr_form_model_results`, which writes `outputs/credit_risk/home_credit_2024/form_models/`.
- Model tuning: `python -m backend.src.credit_risk.experiments.cr_tune_models`, which writes `outputs/credit_risk/home_credit_2024/tuning/` and can be stopped and continued.
