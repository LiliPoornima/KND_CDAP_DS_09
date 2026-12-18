# Component 1: Credit Risk Research Report

**Status:** Completed analysis of two datasets: Home Credit and Bondora
**Branch:** `feature/c1-data-loader`
**Interpretation:** Dataset-specific research evidence; not a production lending model or a worldwide validation study.

## Executive summary

**Main study.** Credit models are often judged on accuracy alone. This study evaluates accuracy, probability calibration, fairness, and explanation stability together, in one reproducible pipeline aimed at thin-file borrowers. It measures what past-behaviour data adds for three model types on Home Credit Default Risk (307,511 loan applications). Settings and thresholds were chosen on validation data, and results come from 61,503 held-out applicants.

- **Past-behaviour features help every model, modestly.** They raised ROC-AUC by 0.016 to 0.020. LightGBM was best, rising from 0.765 to 0.781.
- **No single behavioural group dominates.** Each group adds at most 0.008 ROC-AUC on its own. Store and cash loan records and installment payments add the most on average.
- **Accuracy did not cost fairness here, but large gaps remain.** With LightGBM, adding behaviour narrowed the age gap in wrongly flagged applicants from 31 to 29 percentage points.
- **Explanations are stable within a model type but not between types.** Retraining the same type kept 67% to 79% of the top 10 features in common. Logistic Regression and the tree models shared 6% or less.
- **Credit history matters for thin-file borrowers.** A model using application details only reached ROC-AUC 0.650. Its share of wrongly flagged applicants ranged from 7.8% (65+) to 37.6% (18–24).

**Extension: an extra check in other countries.** A smaller study of 299,236 Bondora loans from Estonia, Finland, and Spain tests whether the thin-file problem also appears elsewhere. Thin-file borrowers were wrongly flagged more often in all 24 tests. Models did not transfer well to an unseen country (ROC-AUC below 0.60), and local loans did not reliably improve fairness.

## Research gap and novelty

| Gap | How this study addresses it |
|---|---|
| **Unified evaluation:** discrimination, calibration, fairness, and explanation stability are often reported separately | All four are measured for the same models and test applicants (RQ6) |
| **Feature contribution:** the added value of behavioural feature groups is not always isolated | Five groups are added and removed one at a time (RQ1, RQ5) |
| **Explanation reliability:** an explanation may change after retraining or a change of model | SHAP is compared across refits and across three model types (RQ4) |
| **Public-data limits:** public datasets hold only partial proxies for alternative data and may lack thin-file labels | Proxies are named as proxies, and thin-file borrowers are approximated in two stated ways |
| **Reporting:** studies can overstate the role of alternative data | No claim is made about mobile, telecom, or utility data |

The novelty is methodological and empirical: these checks are combined in one reproducible credit-scoring pipeline. SHAP, fairness metrics, calibration, and the models themselves are not new.

### Choice of datasets

The proposal listed Give Me Some Credit as the primary candidate, with Taiwan Default of Credit Card Clients and Home Credit as secondary candidates, and left the final choice until after data inspection. Home Credit became the main dataset because:

- Its linked history tables allow behavioural groups to be tested separately.
- It supports a model without credit history, which represents a thin-file applicant.
- It contains age and gender for the fairness audit.

Neither of the other two candidates identifies thin-file borrowers. Both were analysed in an earlier stage of the project and then removed to focus the study. Their code and results remain in the Git history. Bondora was added because it identifies customers who are new to the lender.

## Scope

Neither dataset contains direct mobile-wallet, telecom, or utility-payment records. Engineered repayment-history features are proxies for behavior available in these datasets. Home Credit does not label thin-file borrowers or state its geography. Bondora covers three known countries and identifies borrowers who are new to its platform, although their credit history elsewhere is unknown. The findings therefore do not establish global performance.

## Research questions and findings

RQ1 to RQ6 are the main questions and use Home Credit. RQ7 and RQ8 belong to the [cross-country extension](#extension-cross-country-study-bondora-loans).

Results for feature groups, LightGBM, and model types come from one study in which every model uses the same rows. LightGBM uses no class weights; the other two models use balanced class weights, as in the original baselines. Intervals are 95% and use 1,000 paired bootstrap resamples of the test applicants.

### RQ1 — Do behavior-derived features add predictive value?

Yes, modestly, for all three models. The conventional set has 124 predictors: application details, external credit scores, and credit-enquiry counts. The full set adds 75 features built from past borrowing and repayment.

| Model | ROC-AUC, conventional | ROC-AUC, behaviour only | ROC-AUC, full | Gain from behaviour (95% CI) |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.750 | 0.687 | 0.770 | 0.020 (0.017–0.023) |
| Random Forest | 0.745 | 0.679 | 0.761 | 0.016 (0.012–0.021) |
| LightGBM | 0.765 | 0.706 | 0.781 | 0.016 (0.013–0.019) |

Behaviour alone is weaker than conventional features, but the two together are best. These comparisons describe predictive value and do not identify causal effects.

### RQ2 — Do error rates and selection rates vary across observed groups?

Yes. For the Home Credit Random Forest, the largest reported gaps were age-band selection rate (0.442; 95% CI 0.421–0.463) and true-positive rate (0.676; 95% CI 0.579–0.753). Its two supported gender categories had a selection-rate gap of 0.057 (95% CI 0.051–0.064).

**Does adding behaviour change this?** It narrowed the gaps in wrongly flagged applicants for Logistic Regression and LightGBM. For Random Forest, the age interval includes zero.

| Model | Age gap in false-positive rate, conventional | Full | Change (95% CI) |
|---|---:|---:|---:|
| Logistic Regression | 0.522 | 0.488 | −0.035 (−0.054 to −0.016) |
| Random Forest | 0.422 | 0.406 | −0.016 (−0.035 to 0.004) |
| LightGBM | 0.312 | 0.287 | −0.025 (−0.042 to −0.009) |

The gaps stay large in every case. Each feature set has its own threshold, so part of a change can come from a different share of applicants being flagged.

This is a partial audit, not a comprehensive fairness determination. Home Credit has no race or ethnicity field, and its `XNA` gender category has too little support for stable rate comparisons. Paired bootstrap intervals are available for how gaps change when prior history is removed; they remain conditional on the saved test rows and are not causal effects.

#### Subgroup outcomes across feature ablations

For each predefined ablation, the model was refitted on the same training split, its threshold was selected on validation data, and rates were calculated on the held-out test split. Groups below the project support rules remain in the saved tables with their support flags; gap values are calculated only across eligible groups for that metric. The Home Credit scenario-to-scenario gap changes use paired, outcome-stratified bootstrap intervals.

| Dataset / audit attribute | Full-model gap | Feature removal | Gap after removal | Reading |
|---|---:|---|---:|---|
| Home Credit / age selection rate | 0.442 | prior repayment history | 0.457 | Slightly higher; large in both scenarios |
| Home Credit / age TPR | 0.676 | prior repayment history | 0.689 | Slightly higher; large in both scenarios |

Full per-group rates and support counts are saved as `feature_ablation_subgroup_metrics.csv` beside the ablation results and are shown in the Credit Risk page's Feature ablation tab.

For Home Credit, removing prior-repayment history increased the gender selection-rate gap by 0.006 (95% CI 0.001–0.012) and the gender FPR gap by 0.005 (0.000–0.011). The changes in age gaps were smaller and their intervals included zero: selection rate +0.014 (−0.005–0.032), TPR +0.013 (−0.071–0.095), and FPR +0.016 (−0.004–0.035). Each interval uses 1,000 paired bootstrap replicates resampled within group and target class (seed 42); it conditions on both scenario predictions, fitted models, selected thresholds, and observed group-by-outcome counts. No multiple-comparison adjustment is applied.

### RQ3 — Are predicted probabilities calibrated?

LightGBM was well calibrated without correction. The other two overpredicted strongly, because balanced class weights distort probabilities. A sigmoid (Platt) correction fitted on validation data fixed this for both.

| Model (full features) | ECE, raw | ECE, corrected | Brier, raw | Brier, corrected |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.325 | 0.005 | 0.193 | 0.067 |
| Random Forest | 0.079 | 0.005 | 0.075 | 0.068 |
| LightGBM | 0.003 | 0.003 | 0.066 | 0.066 |

The rest of this section covers the uncorrected Logistic Regression and Random Forest baselines.

Calibration was assessed with Brier score, log loss, expected calibration error (ECE), and reliability bins. Random Forest had lower Brier score and ECE than Logistic Regression on the test set. ECE used 10 equal-width probability bins. No post-hoc calibration method was fitted to these baselines, and the reported metrics do not by themselves establish that probabilities are calibrated for future populations.

#### Calibration within observed groups

The saved test probabilities were also evaluated within each observed audit group for both baseline models and for each Random Forest feature-ablation scenario. The table shows the unweighted mean of the group ECE values across reportable age groups; age groups are reportable only when they meet the project rules of at least 30 rows and at least 5 events and 5 non-events. Other attributes and every group, including limited-support groups, remain in the detailed output with support flags. Each subgroup ECE uses the same 10 equal-width bins as the overall analysis.

| Dataset | Reportable age groups | Logistic Regression mean subgroup ECE | Random Forest mean subgroup ECE |
|---|---:|---:|---:|
| Home Credit | 6/6 | 0.329 | 0.084 |

For the Random Forest, the unweighted mean age-group ECE was 0.084 with all features and 0.087 without prior repayment history. For the two baseline models, per-group 95% calibration intervals were estimated by resampling within each observed group and target class, holding the 10 equal-width ECE bins fixed. These intervals condition on the fitted models, probabilities, and observed group outcome counts; they do not include model-refit or population-shift uncertainty. Feature-ablation subgroup calibration remains descriptive without intervals, and the baseline intervals have no multiple-comparison adjustment. ECE depends on the chosen bins, while Brier score and log loss also reflect factors beyond calibration. Calibration-in-the-large is saved as mean predicted probability minus observed outcome rate, so positive values indicate average overprediction in that subgroup.

For the 18–24 age group, baseline ECE estimates and within-group 95% intervals were:

| Dataset | Logistic Regression ECE (95% interval) | Random Forest ECE (95% interval) |
|---|---:|---:|
| Home Credit | 0.450 (0.443–0.458) | 0.140 (0.135–0.145) |

This is a descriptive per-group comparison; overlapping or non-overlapping intervals are not a formal paired model test. Other group results and support flags are retained in the saved tables.

Per-group metrics and reliability bins are saved as `subgroup_calibration_metrics.csv` and `subgroup_calibration_bins.csv`; baseline intervals are in `subgroup_calibration_confidence_intervals.csv`. Feature-scenario versions use the `feature_ablation_subgroup_calibration` filename and currently have no intervals. These outputs are available in the Credit Risk page's Performance & calibration and Feature ablation tabs.

### RQ4 — Are model explanations stable across fits?

They are stable when the same type of model is retrained, but they depend strongly on the type of model. Each model was trained on five different 70% samples and explained on the same 100 test applicants. SHAP values were added up to the 199 original features, and preprocessing was refitted every time.

| Comparison | Feature-rank correlation | Top-10 overlap (Jaccard) |
|---|---:|---:|
| Logistic Regression, refitted | 0.916 | 0.668 |
| Random Forest, refitted | 0.985 | 0.794 |
| LightGBM, refitted | 0.939 | 0.791 |
| Random Forest against LightGBM | 0.869 | 0.410 |
| Logistic Regression against Random Forest | 0.638 | 0.022 |
| Logistic Regression against LightGBM | 0.601 | 0.064 |

The tree models rely most on external credit scores, while Logistic Regression spreads weight over many related features. Part of the difference is technical: Logistic Regression is explained in log-odds and the tree models in probabilities, and strongly related features can share a linear effect in many ways. **In practice, reasons shown to a bank officer describe one model, not the borrower's true causes of risk.**

Two earlier checks cover the Random Forest only and count each encoded column separately, so their values differ slightly from the table above.

Three-seed Random Forest explanation comparisons had mean feature-rank correlation / top-10 Jaccard overlap / attribution cosine similarity of 0.991 / 0.768 / 0.932. A second check refit Random Forests on five different stratified 70% samples of the training partition, holding the estimator seed, preprocessing, 100 held-out explanation rows, and 100-row training-only SHAP background fixed.

| Dataset | Pairwise fits | Mean feature-rank correlation | Mean top-10 Jaccard overlap | Mean attribution cosine similarity |
|---|---:|---:|---:|---:|
| Home Credit | 10 | 0.988 | 0.855 | 0.918 |

The rankings and signed attribution patterns were similar across these resamples, while top-10 overlap was lower than the rank correlations. Preprocessing was fit once on the full training partition and held fixed so category encoding and feature names stayed identical; this isolates classifier sensitivity to row resampling and does not include preprocessing-fit uncertainty. These checks do not establish stability across new populations, time periods, or datasets. SHAP values describe model associations and are not causal explanations.

### RQ5 — Which behavioural feature groups add the most?

Each group was added alone to the conventional features, and removed alone from the full set. Values are changes in ROC-AUC. An asterisk marks a 95% interval that excludes zero.

| Behavioural group | Added: LR | Added: RF | Added: LightGBM | Removed: LR | Removed: RF | Removed: LightGBM |
|---|---:|---:|---:|---:|---:|---:|
| Store and cash loans | +0.0075* | +0.0037* | +0.0058* | −0.0041* | −0.0022 | −0.0020* |
| Installment payments | +0.0044* | +0.0051* | +0.0051* | −0.0038* | −0.0032* | −0.0030* |
| Previous applications | +0.0050* | +0.0043* | +0.0035* | −0.0021* | −0.0027 | −0.0023* |
| Loans at other lenders | +0.0033* | +0.0030 | +0.0030* | −0.0027* | −0.0019 | −0.0021* |
| Credit card use | +0.0035* | +0.0006 | +0.0033* | −0.0028* | −0.0007 | −0.0010 |

- **Store and cash loans** add the most on average when added alone.
- **Installment payments** cause the largest average loss when removed, and are the only group whose effect is clear in all six tests.
- **Differences between groups are small.** Their intervals often overlap, so the order is not firm.
- **The groups overlap.** Removing one loses little because the others carry similar information.

For comparison, removing the four external credit scores lowered ROC-AUC by 0.024 to 0.036, more than removing all behavioural data.

#### All behavioural features removed: Random Forest baseline

The controlled ablation is summarized below. Thresholds were selected on validation data for each scenario, then applied to the test split. This makes the reported changes descriptive comparisons, not causal effects.

| Dataset | Random Forest feature scenario | Predictors | Test threshold | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|
| Home Credit | Full | 199 | 0.25 | 0.3081 | 0.7614 | 0.2371 |
| Home Credit | Without 75 prior-history features | 124 | 0.25 | 0.2910 | 0.7450 | 0.2224 |

Paired bootstrap intervals compare each reduced-feature scenario with its full-feature model on the same outcome-stratified test-row resamples. Differences below are ablation minus full-model F1; thresholds were selected separately on validation data and held fixed during resampling.

| Dataset | Removed feature group | F1 difference | Paired 95% bootstrap interval |
|---|---|---:|---:|
| Home Credit | Prior repayment history | −0.017 | −0.024 to −0.011 |

Removing Home Credit prior-history features reduced F1 in the paired test-row comparison and increased Brier score and ECE by about 0.002 each. These are conditional, metric-specific comparisons with no multiple-comparison adjustment; they describe the saved test split and do not establish causal feature effects or performance on future populations.

### RQ6 — What trade-offs appear across performance, calibration, fairness, and explanation stability?

This table brings the four checks together for the full feature set.

| Model | ROC-AUC | F1 | ECE (corrected) | Age gap in false-positive rate | Gender gap in false-positive rate | Top-10 overlap when refitted |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.770 | 0.277 | 0.005 | 0.488 | 0.081 | 0.668 |
| Random Forest | 0.761 | 0.308 | 0.005 | 0.406 | 0.045 | 0.794 |
| LightGBM | **0.781** | **0.337** | **0.003** | **0.287** | **0.042** | 0.791 |

LightGBM was best or close to best on every check, so this data shows no strong trade-off between accuracy and the other checks. This does not make it fair: an age gap of 29 percentage points is still large. The models also flag different shares of applicants at their own thresholds, which affects the gaps, so the fairness columns are not a strict ranking.

The earlier comparison of the two uncorrected baselines shows why a single score is not enough.

Home Credit shows a metric trade-off: Random Forest had higher F1 (0.3081 vs. 0.2766) and lower Brier (0.0750 vs. 0.1933) and ECE (0.0791 vs. 0.3249), while Logistic Regression had higher ROC-AUC (0.7695 vs. 0.7614) and PR-AUC (0.2578 vs. 0.2371). Group-rate gaps remain material for some observed groups. Explanation ranks were broadly stable across training-row resamples, although top-10 overlap was lower than rank correlation. No single model is best on every measure, and the analysis does not select a lending policy.

## Application-only thin-file research prototype

The dashboard includes an interactive Home Credit application-only Random Forest that scores a single applicant from fields recorded at application time. It excludes linked bureau, prior-application, installment, POS-cash, and credit-card history predictors. The form derives the same income, credit, goods-price, and employment ratios used during training. On the Home page, it shows a bank officer one of three risk levels, the main reasons in plain words, loan changes that would lower the estimate, and checks to make. The officer records the decision. The Higher level starts at the validation-selected threshold and the Average level at 70% of it. In the test data, 4.6% of applicants at the Lower level, 7.8% at the Average level, and 14.8% at the Higher level had payment difficulty. The detailed Credit Risk page shows the same comparison with the threshold as a research-only YES/NO result. This is not a validated lender approve/decline policy.

The model uses 20 application predictors and the existing 215,257-row training partition. A sigmoid probability calibration is fitted on half of the validation partition; the classification threshold is selected on the other half by maximum F1, and final metrics are measured on the untouched 61,503-row test partition. The selected threshold was 0.10. Test metrics were ROC-AUC 0.650, PR-AUC 0.137, precision 0.148, recall 0.404, F1 0.216, Brier 0.073, and ECE 0.012. Among the 434 test applicants with zero counts across all five linked-history tables (32 positive outcomes), ROC-AUC was 0.657 and Brier score was 0.067. These subgroup estimates have no confidence intervals and are imprecise because the no-linked-history subset is small.

**Very high estimates are not reliable.** Only 59 test applicants received an estimate above 30%, and 4 of them had payment difficulty. The highest estimates went to pensioners, whose employment length is not recorded, and probably reflect overfitting. The form warns the user when an estimate is above 30%. Income and installment must cover the same period: in the training data, the median installment is 16% of income.

The application-only model's held-out gender selection-rate, TPR, and FPR gaps were 0.067 (95% CI 0.059–0.074), 0.091 (0.065–0.117), and 0.058 (0.050–0.064). Its age-group gaps were 0.315 (0.292–0.340), 0.440 (0.357–0.530), and 0.298 (0.273–0.323), respectively. These use 1,000 within-group bootstrap replicates (seed 42) and condition on this fitted model, the selected threshold, and observed group outcomes. The age-group TPR gap is substantial. The applicant form's probability, risk level, and local SHAP explanation are descriptive outputs from this research model. Its F1-selected threshold is not a lending-policy cutoff, and no safe loan-amount policy is learned from the supplied dataset. Local, time-relevant repayment outcomes and an explicit lender policy would be needed before drawing lending conclusions.

## Extension: cross-country study (Bondora loans)

### Purpose

This is a supporting check, not the main study. Home Credit does not state where its applicants live, so it cannot show whether a credit model still works in a country it was not trained on. Bondora, a peer-to-peer lending platform, publishes loans from several countries in one format with one default definition. This study uses them to answer two further questions:

- **RQ7:** How well do credit-risk models work in a country absent from their training data, and are thin-file borrowers treated differently there?
- **RQ8:** How many local loans are needed to adapt such a model?

### Data and method

| Item | Choice |
|---|---|
| Loans | 299,236 loans issued from 2014 to 2023: Estonia 151,997, Finland 116,422, Spain 30,817 |
| Target | Default within 12 months of the loan date. Only loans with a full 12 months of follow-up before 23 May 2024 are kept |
| Default rate | Estonia 14.9%, Finland 18.7%, Spain 53.6% |
| Predictors | 10 features known at application, with money amounts expressed relative to the borrower's income or to the previous year's national income per person (World Bank) |
| Never used as predictors | Country, age, gender, education, Bondora's own rating and interest rate, and anything recorded after the loan started |
| Split | 60/20/20 train/validation/test by borrower, because 75.3% of loans come from borrowers with more than one loan |
| Thin-file borrower | A new Bondora customer with no earlier Bondora loan. Credit history at other lenders is unknown |

The file holds 389,970 loans. Excluded were 84,179 without full follow-up, 5,242 issued before 2014, and 1,313 from outside the three countries or without a recognised country code.

Each country was tested in two ways on the same held-out loans. The **home-country** model was trained on that country. The **unseen-country** model was trained, tuned, and calibrated only on the other two. Four model types were compared, with settings chosen by validation ROC-AUC and probabilities calibrated on validation data.

### RQ7 — Do models work in an unseen country?

**Performance fell in every country and for every model type.** ROC-AUC measures ranking (0.50 is chance). ECE measures the error in predicted probabilities (0 is ideal).

| Country | Model | ROC-AUC, home | ROC-AUC, unseen | Difference (95% CI) | ECE, home | ECE, unseen |
|---|---|---:|---:|---:|---:|---:|
| Estonia | Logistic Regression | 0.614 | 0.585 | −0.029 (−0.035 to −0.023) | 0.005 | 0.115 |
| Estonia | Random Forest | 0.644 | 0.591 | −0.053 (−0.062 to −0.045) | 0.006 | 0.162 |
| Estonia | XGBoost | 0.649 | 0.593 | −0.056 (−0.065 to −0.048) | 0.004 | 0.177 |
| Estonia | LightGBM | 0.652 | 0.591 | −0.060 (−0.069 to −0.052) | 0.004 | 0.178 |
| Finland | Logistic Regression | 0.629 | 0.570 | −0.059 (−0.067 to −0.051) | 0.019 | 0.067 |
| Finland | Random Forest | 0.719 | 0.593 | −0.125 (−0.135 to −0.116) | 0.011 | 0.069 |
| Finland | XGBoost | 0.729 | 0.594 | −0.135 (−0.145 to −0.126) | 0.009 | 0.073 |
| Finland | LightGBM | 0.728 | 0.581 | −0.147 (−0.157 to −0.137) | 0.008 | 0.066 |
| Spain | Logistic Regression | 0.610 | 0.564 | −0.046 (−0.057 to −0.034) | 0.012 | 0.342 |
| Spain | Random Forest | 0.633 | 0.562 | −0.071 (−0.087 to −0.056) | 0.017 | 0.316 |
| Spain | XGBoost | 0.628 | 0.571 | −0.057 (−0.073 to −0.042) | 0.010 | 0.317 |
| Spain | LightGBM | 0.628 | 0.570 | −0.058 (−0.075 to −0.044) | 0.013 | 0.319 |

- **Ranking was weak.** No unseen-country model reached a ROC-AUC of 0.60. Home-country models were also modest, from 0.61 to 0.73.
- **Predicted risk was badly wrong.** In Spain, unseen-country models predicted an average risk of 19% to 21%, against an actual default rate of 53% in the test loans. In Estonia they predicted 26% to 33%, against 15%.
- **More complex models did not transfer better.** They gained most at home and lost that advantage abroad.

#### What the models learned

SHAP values were compared for the home-country LightGBM models, using 2,000 test loans per country. The table gives the rank correlation between each feature and its SHAP value: positive means that higher values raise predicted risk.

| Feature | Estonia | Finland | Spain |
|---|---:|---:|---:|
| Income relative to national average | −0.24 | +0.61 | −0.67 |
| Previous loan amounts relative to income | −0.46 | +0.62 | −0.78 |
| Loan amount relative to income | +0.63 | +0.83 | +0.02 |
| Number of previous loans | −0.90 | −0.84 | −0.80 |
| Years with current employer | −0.92 | −0.86 | −0.89 |
| Home ownership | −0.87 | −0.86 | −0.83 |

Three features pointed the same way everywhere, but income and previous borrowing reversed direction between countries. Feature-importance rankings also agreed only weakly between home-country models (rank correlations 0.26 to 0.48). Together with the different default rates, this is a plausible reason for the poor transfer. SHAP describes what the models learned and does not show what causes default.

#### Thin-file borrowers

The table shows LightGBM false-positive rates: the share of borrowers who did **not** default but were flagged as high risk. Here the threshold maximises balanced accuracy on validation data.

| Country | Model | Has history | Thin-file | Gap (95% CI) |
|---|---|---:|---:|---:|
| Estonia | Home | 0.383 | 0.619 | 0.237 (0.223–0.249) |
| Estonia | Unseen | 0.495 | 0.752 | 0.257 (0.245–0.270) |
| Finland | Home | 0.269 | 0.389 | 0.120 (0.107–0.132) |
| Finland | Unseen | 0.306 | 0.704 | 0.398 (0.385–0.410) |
| Spain | Home | 0.118 | 0.560 | 0.442 (0.411–0.471) |
| Spain | Unseen | 0.538 | 0.691 | 0.153 (0.115–0.189) |

- **Thin-file borrowers were wrongly flagged more often in all 24 combinations** of country, model type, and training setup.
- **The effect of transfer differed by country.** The gap more than tripled in Finland and changed little in Estonia. It narrowed in Spain only because many more borrowers with a history were wrongly flagged, which is not an improvement.
- **Part of the gap reflects real differences in default rates.** Thin-file borrowers defaulted more often in each country (Estonia 17.8% against 13.5%, Finland 20.0% against 16.7%, Spain 57.9% against 41.8%).
- **Age and gender:** age-band false-positive gaps reached 0.566 (Spain, home-country Logistic Regression). Gender gaps were at most 0.046 in Estonia and Finland. Gender was not assessed for Spain, where it is known for only 46.6% of loans.

### RQ8 — How many local loans are needed?

Random samples of 500 to 10,000 local loans were used in different ways, with five repeats per sample size. Two approaches are shown below. **Recalibration** keeps the foreign model and only corrects its probabilities. **Combined training** refits LightGBM on foreign and local loans, giving each group equal total weight.

| Measure | Country | No local loans | 500 | 2,000 | 10,000 | All local loans |
|---|---|---:|---:|---:|---:|---:|
| ECE, recalibrated | Estonia | 0.181 | 0.028 | 0.008 | 0.004 | 0.003 |
| ECE, recalibrated | Finland | 0.072 | 0.014 | 0.011 | 0.005 | 0.010 |
| ECE, recalibrated | Spain | 0.315 | 0.041 | 0.018 | 0.014 | 0.011 |
| ROC-AUC, combined | Estonia | 0.594 | 0.563 | 0.574 | 0.604 | 0.655 |
| ROC-AUC, combined | Finland | 0.590 | 0.634 | 0.658 | 0.690 | 0.729 |
| ROC-AUC, combined | Spain | 0.576 | 0.577 | 0.603 | 0.617 | 0.624 |

The last column is a LightGBM model trained and calibrated only on all available local loans: 121,782 in Estonia, 92,895 in Finland, and 24,623 in Spain.

- **Correct average risk levels need little local data.** Recalibration on 500 loans removed 80% to 87% of the calibration error. It cannot improve ranking.
- **Better ranking needs much more.** Combined training helped from 500 loans in Finland and about 1,000 in Spain. In Estonia it was worse than the foreign model until between 5,000 and 10,000 loans.
- **Foreign loans added little once local data grew.** From 5,000 local loans, LightGBM trained on local loans alone came within about 0.015 ROC-AUC of combined training.
- **Neither approach reliably reduced the thin-file gap.** Recalibration left it almost unchanged. With 10,000 local loans, combined training narrowed it in Finland (0.437 to 0.243) but widened it in Estonia (0.270 to 0.412) and Spain (0.146 to 0.352). These figures use the sample default rate as the threshold, so they differ slightly from the RQ7 table.

**Practical reading:** a lender entering a new country should not use a foreign model unadjusted. A few hundred local outcomes can correct the overall risk level, but reliable ranking needs thousands, and fairness must be checked separately at each stage.

### Limits of the cross-country study

- The evidence covers three European countries and one lending platform. It does not establish how models transfer to other regions or lenders.
- Only accepted and funded loans are observed, so results may not apply to rejected applicants.
- The split is by borrower, not by time. Performance on future loans was not tested, and the RQ8 samples come from all years. A real lender would also wait 12 months to observe each outcome.
- Confidence intervals resample individual loans. Many borrowers have several loans, so the true uncertainty is larger. The intervals also exclude model refitting and have no adjustment for multiple comparisons.
- Earlier exploratory models were scored on a similar held-out split before the final analysis. Model settings were still chosen on validation data only.
- With small samples, the fitted probability correction sometimes reversed the risk ranking by chance. In those runs, only the average risk level was corrected. This rule was added after a first run revealed the problem.

## Data and evaluation protocol: Home Credit

| Item | Choice |
|---|---|
| Observations | 307,511 labeled applications; 24,825 positive labels (8.07%) |
| Target | Payment difficulty on early installments of the sampled loan |
| Geography | Not established by the supplied competition files |
| Split | Stratified 215,257 / 30,751 / 61,503 train/validation/test |
| Predictors | 199, including 75 application-time-safe history aggregates |

The application table has substantial missingness; preprocessing was fit within the training pipeline. Prior-history tables were aggregated in chunks with relative-date checks to exclude information after the application time; 305,311 of 307,511 labeled applicants matched the aggregated history, leaving 2,200 without a match.

The threshold search selected a validation F1 threshold and froze it for the test evaluation. Performance confidence intervals use 1,000 outcome-stratified test-row bootstrap replicates (seed 42) and condition on the fitted model, selected threshold, and observed test class counts. They do not include refitting, threshold-selection, or population-shift uncertainty. Fairness intervals use 1,000 within-group bootstrap replicates. Project reporting eligibility is at least 30 rows per group and at least 5 positive and negative cases for TPR/FPR; this is a reporting rule, not a guarantee of statistical or legal sufficiency.

## Held-out model comparison

| Dataset | Model | Threshold | F1 | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| Home Credit | Logistic Regression | 0.50 | 0.2766 | 0.7695 | 0.2578 | 0.1933 | 0.3249 |
| Home Credit | Random Forest | 0.25 | 0.3081 | 0.7614 | 0.2371 | 0.0750 | 0.0791 |

The Random Forest F1 95% interval is 0.300–0.316. Paired intervals below estimate the Random Forest minus Logistic Regression metric difference using the same outcome-stratified test-row resamples for both models. Positive differences favor Random Forest for F1, ROC-AUC, and PR-AUC; negative differences favor it for Brier score and ECE, where lower values are better.

| Dataset | Metric | Difference (RF − LR) | Paired 95% bootstrap interval |
|---|---|---:|---:|
| Home Credit | F1 | +0.031 | +0.025 to +0.038 |
| Home Credit | ROC-AUC | −0.008 | −0.012 to −0.004 |
| Home Credit | PR-AUC | −0.021 | −0.029 to −0.012 |
| Home Credit | Brier score | −0.118 | −0.120 to −0.117 |
| Home Credit | ECE | −0.246 | −0.247 to −0.245 |

Each interval uses 1,000 paired bootstrap replicates (seed 42), stratified within the observed test outcome classes, with both validation-selected thresholds frozen. These intervals condition on the fitted models and observed class counts; they do not include refitting, threshold-selection, or population-shift uncertainty. No multiplicity adjustment is applied across metrics, so treat the intervals as metric-specific evidence rather than a single confirmatory test.

## Subgroup support and selected Random Forest gaps

The table reports max-minus-min gaps among eligible groups. Rates are rounded to three decimals.

| Dataset / attribute | Eligible groups | Selection-rate gap (95% CI) | TPR gap (95% CI) | FPR gap (95% CI) |
|---|---:|---:|---:|---:|
| Home Credit / gender | 2 identified categories | 0.057 (0.051–0.064) | 0.065 (0.039–0.096) | 0.045 (0.038–0.051) |
| Home Credit / age | 6/6 | 0.442 (0.421–0.463) | 0.676 (0.579–0.753) | 0.406 (0.383–0.428) |

Home Credit's `XNA` gender category has only two test records and is not compared. Group labels and categories reflect the supplied dataset; they should not be equated with a complete protected-class audit.

## Global and local explanations

The largest mean absolute SHAP features for the Random Forest model were:

| Dataset | Top features (mean absolute SHAP, descending) |
|---|---|
| Home Credit | `MEAN_EXTERNAL_SCORE` (0.0204), `EXT_SOURCE_2` (0.0106), `EXT_SOURCE_3` (0.0093), `CREDIT_TO_GOODS_RATIO` (0.0056), `EXT_SOURCE_1` (0.0055) |

Sampled per-row SHAP contributions are saved under `completion_run/explainability/` and are available in the Credit Risk page. A contribution indicates how a feature moves that fitted model's output relative to its SHAP baseline for that example; it is not a causal effect or an individual credit recommendation.

## Answers and scope limits

- The models can rank risk in these historical datasets, but performance depends on the metric, the available features, and the country.
- Behavior-history features improved ROC-AUC for all three Home Credit models; the evidence does not validate mobile-wallet, telecom, or utility data.
- Subgroup gaps were assessed for the full baselines, the Random Forest ablation, and the application-only prototype. Only observed attributes were available and sparse groups remain limited. Home Credit prototype and prior-history-ablation gap intervals are conditional on the fixed fitted models and held-out sample; they do not establish fairness for future applicants.
- Overall and group-level calibration were measured for Home Credit. No post-hoc calibration was applied to its baselines; the Home Credit prototype and the Bondora models were calibrated on validation data. Future-population calibration is unknown.
- Models trained on other countries performed clearly worse in Estonia, Finland, and Spain. Local outcome data are needed before a model is used in a new country.
- Thin-file borrowers, defined as new Bondora customers, had higher false-positive rates in every cross-country test. This was measured on one platform and was not resolved by recalibration or local retraining.
- Random Forest explanation stability was checked across three estimator seeds and five stratified training-row resamples. The resampling analysis holds the estimator seed and preprocessing fixed; it does not measure new split, time-period, or population variability. The comparison across model types uses 100 explained applicants and one set of data splits.
- Results are not pooled across datasets and do not support worldwide coverage, causal claims, a lending-policy recommendation, or production deployment.

## Sources and reproducibility

- Home Credit competition and source tables: [Kaggle Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk).
- Bondora loans: public Bondora loan data file (`LoanData.csv`) obtained from Kaggle, with defaults recorded until 23 May 2024. The raw file remains outside the repository.
- National income: [World Bank GNI per capita in current local currency, NY.GNP.PCAP.CN](https://data.worldbank.org/indicator/NY.GNP.PCAP.CN).
- Bondora results are stored in `outputs/credit_risk/bondora/`: `audit/` (data checks), `country_transfer/` (RQ7 performance), `transfer_fairness_shap/` (RQ7 fairness and SHAP), and `local_adaptation/` (RQ8). They are reproduced with the `bondora.audit`, `experiments.cr_country_transfer`, `experiments.cr_transfer_fairness_shap`, and `experiments.cr_local_adaptation` modules of `backend.src.credit_risk`, run with `python -m`.
- For Home Credit, model comparisons, bootstrap intervals, subgroup fairness and calibration summaries, feature-ablation results, SHAP tables, three-seed stability outputs, five-resample explanation-stability outputs, and the run manifest are stored in `outputs/credit_risk/home_credit/completion_run/`. The source archive remains outside the repository.
- The feature-group, LightGBM, and model-type explanation results are stored in `outputs/credit_risk/home_credit/feature_group_study/` and are reproduced with `python -m backend.src.credit_risk.experiments.cr_feature_group_study`.
- The thin-file model's results are stored in `outputs/credit_risk/home_credit/application_model/` and are reproduced with `python -m backend.src.credit_risk.experiments.cr_application_model_results`.
