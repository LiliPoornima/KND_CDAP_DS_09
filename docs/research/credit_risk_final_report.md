# Component 1: Credit Risk Research Report

**Title:** Fairness-stable and explainable behavioural-data credit scoring for thin-file borrowers
**Status:** Main study completed on Home Credit Default Risk
**Branch:** `feature/c1-data-loader`
**Interpretation:** Dataset-specific research evidence. This is not a production lending model or a validation for any country.

## Executive summary

Credit models for borrowers with little credit history are usually judged on accuracy alone, and usually across all applicants at once. This study adds five types of past-behaviour data one at a time. For each type it measures four things separately for **thin-file borrowers**, defined as applicants with **no credit bureau record**: prediction, calibration, fairness and SHAP explanation stability. The data is Home Credit Default Risk: 307,511 applications, of which 61,503 are held-out test applicants. 8,776 of the test applicants (14.3%) are thin-file.

- **Past behaviour helps thin-file borrowers more than others.** With LightGBM, adding all past behaviour raised ROC-AUC by 0.025 for thin-file borrowers (95% CI 0.016–0.035), against 0.015 (0.011–0.018) for borrowers with a bureau record. All four models show the same pattern.
- **Store and cash loans, instalment payments and previous applications help thin-file borrowers.** Each was added on its own to application details and external scores. The gains were +0.014, +0.011 and +0.009 ROC-AUC, and every interval excludes zero. Credit card use added +0.004, with an interval that includes zero. Bureau records add nothing for thin-file borrowers, because they have none.
- **Calibration stays good.** Thin-file calibration error (ECE) was 0.011 or less for every model with all features. Thin-file risk was underestimated slightly, by 0.1 to 1.1 percentage points.
- **Thin-file borrowers are wrongly flagged more often.** When the same 30% of applicants are flagged, 35.5% of thin-file borrowers who repaid were flagged, against 24.8% of others (LightGBM, all features). Instalment payments and store and cash loans narrowed this gap by about 1 point. Age gaps stay large (43 points within thin-file borrowers).
- **Explanations are less stable than rankings suggest.** Feature rankings agreed closely when the model was retrained on other samples (rank correlation 0.95). But the top 10 reasons overlapped only 0.84 for thin-file borrowers and 0.68 for others. Adding a data type usually made the top 10 less stable.
- **A working tool for bank officers.** The Home page scores an applicant with and without past behaviour, gives a loan suggestion with reasons, and marks each reason as stable or as "check by hand".

## Research gap and novelty

Studies of alternative or behavioural data for thin-file borrowers usually:

1. report accuracy for all applicants together, so it is not clear whether thin-file borrowers gain;
2. add all extra data at once, so it is not clear which type helps;
3. check fairness and calibration, if at all, for the whole population;
4. show SHAP reasons without testing whether they would survive retraining.

**Gap:** no study tests each type of behavioural data one at a time and measures prediction, calibration, fairness and explanation stability **for thin-file borrowers separately** in the same experiment.

**Novelty:** one experiment that does this for five behavioural data types and four models. It uses paired bootstrap intervals, so each change has an uncertainty range. It is then turned into an officer tool that shows, for each reason, how stable it is. SHAP, fairness metrics, calibration and the models are not new; the combination and the thin-file focus are.

### Research questions

| RQ | Question | Answer in brief |
|---|---|---|
| RQ1 | Does past behaviour improve prediction for thin-file borrowers? | Yes, more than for others (+0.025 vs +0.015 ROC-AUC, LightGBM) |
| RQ2 | Which data type helps most? | Store and cash loans, then instalments and previous applications; differences between them are small |
| RQ3 | Are thin-file risk estimates calibrated? | Yes (ECE ≤ 0.011 for every model), with slight underestimation |
| RQ4 | Is the model fair to thin-file borrowers and across age and gender? | Thin-file borrowers are wrongly flagged about 11 points more often; large age gaps remain |
| RQ5 | Are SHAP reasons stable for thin-file borrowers? | Rankings yes (0.95); top 10 reasons partly (0.84); new data types make them less stable |
| RQ6 | Which model gives the best balance? | LightGBM and XGBoost, which are tied on prediction; LightGBM is used in the tool |

### Choice of dataset

Home Credit is the only dataset. Its linked history tables give five separate behavioural data types, the bureau table defines thin-file borrowers, and it has age and gender for the fairness audit. Give Me Some Credit and Taiwan Default of Credit Card Clients were analysed earlier and removed, because neither identifies thin-file borrowers. A cross-country study on Bondora loans was also removed, to keep the study on thin-file borrowers. Their code and results remain in the Git history.

## Data and design

| Item | Choice |
|---|---|
| Applications | 307,511; 24,825 with payment difficulty (8.07%) |
| Split | Stratified 215,257 train / 30,751 validation / 61,503 test |
| Thin-file | No credit bureau record: 8,776 test applicants (14.3%), 10.1% with payment difficulty against 7.7% for others |
| Application only | 20 fields from the application form |
| Conventional | 124 features: application details, external credit scores and credit-enquiry counts |
| Full | 199 features: conventional plus 75 past-behaviour features |
| Data types | Credit bureau records (24), previous applications (12), instalment payments (11), store and cash loans (14), credit card use (14) |
| Models | LightGBM on 13 feature sets; Logistic Regression, Random Forest and XGBoost on application only, conventional and full |

Past behaviour is aggregated using only information available at the time of application. A missing record is stored as zero with a has-record flag of 0.

Each model is tuned on validation ROC-AUC and then corrected with Platt calibration on validation data. Fairness is measured with the **same 30% of applicants flagged** for every model. This way, differences in the gaps do not come from different flagging rates.

Intervals are 95% and come from 1,000 paired bootstrap resamples of the test applicants (seed 42). The resamples are the same for every model, so each difference is paired. There is no correction for multiple comparisons.

Groups need at least 30 rows. Age has six bands, and gender compares women and men; the `XNA` category is too small to use.

Explanations come from 5 refits on different 70% samples of the training data. Each refit explains the same 1,000 thin-file and 1,000 other test applicants with LightGBM SHAP values. Every pair of refits is compared.

## RQ1 — Does past behaviour help thin-file borrowers?

ROC-AUC on the test applicants, with the change from conventional to full and its 95% interval:

| Model | Thin-file: conventional | Thin-file: full | Change, thin-file | Change, with bureau record |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.713 | 0.746 | +0.032 (0.024–0.040) | +0.017 (0.014–0.020) |
| Random Forest | 0.712 | 0.744 | +0.032 (0.021–0.044) | +0.013 (0.009–0.017) |
| XGBoost | 0.743 | 0.769 | +0.026 (0.017–0.036) | +0.014 (0.011–0.017) |
| LightGBM | 0.743 | 0.768 | +0.025 (0.016–0.035) | +0.015 (0.011–0.018) |

With application details only, LightGBM reached 0.713 for thin-file borrowers and 0.698 for others. External scores and enquiry counts help, and past behaviour helps further. For thin-file borrowers the gain from past behaviour is about twice as large as for others. These results show predictive value; they do not show causes.

## RQ2 — Which data type helps most?

LightGBM. "Added" means the type is added on its own to the conventional set. "Removed" means it is taken out of the full set. The values are changes in thin-file ROC-AUC, with an asterisk where the 95% interval excludes zero.

| Data type | Added: thin-file | Added: with bureau record | Removed: thin-file | Removed: with bureau record |
|---|---:|---:|---:|---:|
| Store and cash loans | +0.0142* | +0.0041* | −0.0038 | −0.0031* |
| Instalment payments | +0.0110* | +0.0021 | −0.0047 | −0.0031* |
| Previous applications | +0.0090* | +0.0040* | −0.0050* | −0.0018 |
| Credit card use | +0.0037 | +0.0015 | −0.0017 | −0.0027* |
| Credit bureau records | −0.0018 | +0.0029* | +0.0010 | −0.0077* |

- **Credit bureau records** help only borrowers who have them. For thin-file borrowers they only say that the record is empty.
- **The types overlap.** Removing any one type loses little, because the others carry similar information.
- **The order is not firm.** The intervals of the top three types overlap.

94% of thin-file test applicants have previous applications at Home Credit. This is why the lender's own records can stand in for a missing bureau record. A thin-file borrower who is also new to the lender would have none of these records; see the limits.

## RQ3 — Are thin-file estimates calibrated?

All features, after Platt calibration:

| Model | ECE, thin-file | ECE, with bureau record | Brier, thin-file | Mean predicted minus observed, thin-file |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.011 | 0.004 | 0.083 | −0.011 |
| Random Forest | 0.003 | 0.003 | 0.083 | −0.001 |
| XGBoost | 0.004 | 0.004 | 0.081 | −0.002 |
| LightGBM | 0.004 | 0.004 | 0.081 | −0.003 |

The models slightly underestimate thin-file risk. Adding past behaviour lowered thin-file ECE clearly for Logistic Regression (−0.003) and Random Forest (−0.008). For XGBoost and LightGBM, the change has an interval that includes zero; LightGBM was already at 0.005. The reliability bins for each model and borrower type are in `calibration_by_group.csv` and on the "How reliable is it?" tab.

## RQ4 — Is it fair to thin-file borrowers?

All features, with 30% of applicants flagged. The table gives false-positive rates, the share of borrowers who repaid and were still flagged.

| Model | Thin-file | With bureau record | Thin-file gap | Change in gap from conventional (95% CI) | Age gap, thin-file | Gender gap, thin-file |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.328 | 0.257 | 0.071 | +0.017 (0.009–0.024) | 0.333 | 0.105 |
| Random Forest | 0.369 | 0.250 | 0.119 | +0.051 (0.043–0.060) | 0.462 | 0.087 |
| XGBoost | 0.362 | 0.248 | 0.115 | +0.022 (0.013–0.030) | 0.432 | 0.105 |
| LightGBM | 0.355 | 0.248 | 0.107 | −0.011 (−0.019 to −0.002) | 0.427 | 0.122 |

- **Thin-file borrowers are flagged more often.** Part of this is real: their recorded payment difficulty is higher (10.1% vs 7.7%). But those who repaid are also flagged more often.
- **Adding past behaviour widened the thin-file gap** for three models, and narrowed it only for LightGBM.
- **Instalment payments and store and cash loans narrowed it** when added alone to LightGBM: by −0.011 (−0.019 to −0.004) and −0.009 (−0.016 to −0.002).
- **The age gaps stay large.** Within thin-file borrowers, the age gap in false-positive rate was 0.33 to 0.46. Adding past behaviour did not change it clearly: every interval includes zero.

This is a partial audit. Home Credit has no race or ethnicity field, and the gaps are measured differences, not causes.

## RQ5 — Are SHAP reasons stable?

LightGBM, averaged over 10 pairs of refits. Top-10 overlap is the Jaccard overlap of the 10 features with the largest mean absolute SHAP value.

| Feature set | Rank correlation, thin-file | Top-10 overlap, thin-file | Rank correlation, others | Top-10 overlap, others |
|---|---:|---:|---:|---:|
| Application only | 0.968 | 1.00 | 0.975 | 1.00 |
| Conventional | 0.952 | 0.93 | 0.954 | 1.00 |
| + credit bureau records | 0.939 | 0.83 | 0.954 | 0.84 |
| + previous applications | 0.952 | 0.85 | 0.950 | 0.79 |
| + instalment payments | 0.951 | 0.76 | 0.955 | 0.76 |
| + store and cash loans | 0.953 | 0.89 | 0.954 | 0.84 |
| + credit card use | 0.955 | 1.00 | 0.954 | 0.84 |
| Full | 0.947 | 0.84 | 0.954 | 0.68 |

- **The rankings are stable**: every correlation is above 0.93.
- **The top 10 is not.** Each extra data type brings features that are close to one another and that swap places between refits. Instalment payments do this most.
- **The officer tool makes this visible.** Each reason is counted across the 5 refits for that applicant. A reason is labelled *Stable* (5 of 5), *Mostly stable* (3–4) or *Check by hand* (2 or fewer). These cut-offs are our own choice, not a standard.

External credit scores are the largest SHAP feature for both borrower types: 13.5% of total importance for thin-file borrowers and 12.0% for others. Past behaviour accounts for 40% of the total for thin-file borrowers and 39% for others.

## RQ6 — Which model gives the best balance?

| Model | ROC-AUC | Thin-file ROC-AUC | Thin-file ECE | Thin-file gap in false-positive rate | Thin-file age gap |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.769 | 0.746 | 0.011 | **0.071** | **0.333** |
| Random Forest | 0.764 | 0.744 | **0.003** | 0.119 | 0.462 |
| XGBoost | **0.781** | **0.769** | 0.004 | 0.115 | 0.432 |
| LightGBM | **0.781** | 0.768 | 0.004 | 0.107 | 0.427 |

LightGBM and XGBoost are tied on prediction: XGBoost minus LightGBM was +0.001 (−0.004 to 0.006) for thin-file borrowers. Both are better than Logistic Regression and Random Forest by about 0.02.

Logistic Regression has the smallest thin-file and age gaps, but it predicts worse. **There is a trade-off between prediction and these fairness gaps.** No model is best on every check. LightGBM is used in the tool because it is tied for the best prediction and has native SHAP values.

## The officer tool (Home page → Credit Risk)

The tool fits two LightGBM models on the same applicants:

- **Application only:** 20 fields.
- **With past behaviour:** the 20 fields, 11 past-behaviour inputs and 5 has-record flags.

The officer enters the application and, optionally, each type of past behaviour. A type that is not ticked is sent as "no record", in the same way as in the training data. Probabilities are calibrated on validation data. The Higher level starts at 10% and the Average level at 7%.

| Test applicants | Application only: ROC-AUC | With past behaviour: ROC-AUC | With past behaviour: ECE |
|---|---:|---:|---:|
| All | 0.702 | 0.730 | 0.003 |
| Thin-file | 0.714 | 0.728 | 0.003 |
| With bureau record | 0.698 | 0.728 | 0.004 |

With past behaviour, recorded payment difficulty by level was:

| Level | All applicants | Rate | Thin-file applicants | Rate |
|---|---:|---:|---:|---:|
| Lower | 36,506 | 3.9% | 3,988 | 4.1% |
| Average | 9,855 | 8.2% | 1,672 | 8.9% |
| Higher | 15,142 | 18.0% | 3,116 | 18.5% |

The tool shows:

- the risk with and without past behaviour;
- the main reasons, each with its data type and its stability label;
- what change would lower the risk;
- checks to make, and a loan suggestion.

The suggestion rules:

- **Give the loan:** the risk is not Higher and there are no warnings.
- **Check first:** the risk is Higher, or there is any warning.
- **Don't give this loan as requested:** the risk is Higher and there is a serious warning.

Serious warnings are instalments of 30% of income or more, including entered debts, and entered missed payments. Other warnings are:

- no past behaviour entered;
- a main reason marked *Check by hand*;
- an estimate above 30%;
- unusual amounts.

The officer always decides. The tool does not approve or reject loans.

## Limits

- **Behavioural data, not alternative data.** Home Credit has no mobile-money, telecom or utility records. The five types are lending records, so the results do not show what such alternative data would add.
- **Thin-file is not "no history".** 94% of thin-file applicants had applied to Home Credit before, so the lender's own records filled the gap. Results for applicants who are new to the lender and have no bureau record are not established.
- **One lender, one period, no stated country.** Home Credit does not state its geography, and nothing here has been validated for Sri Lankan borrowers.
- **Test applicants are reused.** The same test rows serve every comparison, and there is no correction for multiple comparisons. Treat each interval as evidence for that comparison only.
- **Stability is for row resampling only.** It does not cover new periods or populations. SHAP describes what the model uses, not what causes a borrower to miss payments.
- **The fairness audit is partial.** It covers only age and gender at a fixed 30% flagged share.

## Earlier baselines

Before the main study, Logistic Regression and Random Forest baselines were run with validation-selected F1 thresholds. The baselines had no calibration correction.

| Model | Threshold | F1 | ROC-AUC | PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.50 | 0.2766 | 0.7695 | 0.2578 | 0.1933 | 0.3249 |
| Random Forest | 0.25 | 0.3081 | 0.7614 | 0.2371 | 0.0750 | 0.0791 |

Fairness audits, group calibration and explanation-stability checks for these baselines are in `outputs/credit_risk/home_credit/completion_run/`. They are shown on the detailed Credit Risk page.

## Sources and reproducibility

- Data: [Kaggle Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk). The archive is kept outside the repository.
- Main study: `python -m backend.src.credit_risk.experiments.cr_behaviour_ablation`. It writes `outputs/credit_risk/home_credit/behaviour_ablation/`: metrics, intervals, paired differences, fairness and calibration by group, explanation stability and SHAP importance. The full run takes about one hour.
- Officer tool models: `python -m backend.src.credit_risk.experiments.cr_form_model_results`, which writes `outputs/credit_risk/home_credit/form_models/`.
- Baselines and manifest: `outputs/credit_risk/home_credit/completion_run/`.
