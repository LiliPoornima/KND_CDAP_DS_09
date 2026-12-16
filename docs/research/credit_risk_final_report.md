# Component 1: Credit Risk Research Report

**Status:** Completed analysis of three single-population datasets and one cross-country dataset  
**Branch:** `feature/c1-data-loader`  
**Interpretation:** Dataset-specific research evidence; not a production lending model or a worldwide validation study.

## Executive summary

This study has two parts. The first evaluates Logistic Regression and Random Forest baselines on three datasets with different populations and default definitions: Give Me Some Credit, Taiwan Default of Credit Card Clients, and Home Credit Default Risk. The datasets were split and evaluated separately. Thresholds were chosen on validation data and frozen for the held-out test results.

The second part tests whether models work in a country they were not trained on, using 299,236 Bondora loans from Estonia, Finland, and Spain. The main findings are:

- **Models did not transfer well.** In an unseen country, ROC-AUC fell by 0.03 to 0.15 and stayed below 0.60, and predicted risks were far from actual default rates.
- **Thin-file borrowers were wrongly flagged more often** than borrowers with a credit history in every test, and transfer greatly widened this gap in Finland.
- **About 500 local loans corrected most of the error in predicted risk**, but better ranking needed roughly 500 to 10,000 local loans depending on the country, and neither approach reliably improved fairness.

In the first part, Random Forest had higher test F1 and ROC-AUC on Give Me Some Credit and Taiwan. On Home Credit, Random Forest had higher F1 and lower Brier score and expected calibration error, while Logistic Regression had higher ROC-AUC and PR-AUC. These differences are descriptive for these splits; the confidence intervals below are not paired tests of model differences.

None of the datasets contains genuine mobile-wallet, telecom, or utility-payment records. Engineered repayment-history features are proxies for behavior available in these datasets. The first three datasets do not identify thin-file borrowers, and Taiwan is the only geography their documentation establishes. Bondora adds three known countries and identifies borrowers who are new to its platform, although their credit history elsewhere is unknown. The findings therefore do not establish global performance.

## Research questions and findings

RQ1 to RQ6 cover the first three datasets. RQ7 and RQ8 are answered in the [cross-country study](#cross-country-study-bondora-loans).

### RQ1 — Do behavior-derived features add predictive value?

Feature ablations show dataset-specific patterns. Removing Home Credit's 75 aggregated prior-history predictors reduced Random Forest F1 from 0.3081 to 0.2910 and ROC-AUC from 0.7614 to 0.7450. Removing Taiwan repayment-status history or monthly amount history also reduced F1 and ROC-AUC. In Give Me Some Credit, removing the two engineered delinquency aggregates caused only a small F1 decrease (0.4102 to 0.4074). These comparisons are descriptive: feature removals can change the fitted model, and they do not identify causal effects.

### RQ2 — Do error rates and selection rates vary across observed groups?

The supported-group audit found differences across age, dependents, gender, sex, education, and marital-status categories where those fields exist. For the Home Credit Random Forest, the largest reported gaps were age-band selection rate (0.442; 95% CI 0.421–0.463) and true-positive rate (0.676; 95% CI 0.579–0.753). Its two supported gender categories had a selection-rate gap of 0.057 (95% CI 0.051–0.064).

This is a partial audit, not a comprehensive fairness determination. Give Me Some Credit has no sex/gender, race, or ethnicity fields; none of the three datasets has race or ethnicity. Several Taiwan categories and Home Credit's `XNA` gender category have too little support for stable rate comparisons. For the Home Credit prior-history ablation, paired bootstrap intervals are available for scenario-to-scenario gap changes; they remain conditional on the saved test rows and are not causal effects.

#### Subgroup outcomes across feature ablations

For each predefined ablation, the model was refitted on the same training split, its threshold was selected on validation data, and rates were calculated on the held-out test split. Groups below the project support rules remain in the saved tables with their support flags; gap values are calculated only across eligible groups for that metric. The Home Credit scenario-to-scenario gap changes use paired, outcome-stratified bootstrap intervals.

| Dataset / audit attribute | Full-model gap | Feature removal | Gap after removal | Reading |
|---|---:|---|---:|---|
| Give Me Some Credit / age selection rate | 0.139 | delinquency aggregates | 0.146 | Slightly higher |
| Give Me Some Credit / age TPR | 0.226 | delinquency aggregates | 0.272 | Higher |
| Taiwan / age selection rate | 0.094 | repayment-status history | 0.166 | Higher |
| Taiwan / education selection rate | 0.212 | repayment-status history | 0.286 | Higher; only support-eligible groups contribute |
| Taiwan / age selection rate | 0.094 | monthly amount history | 0.037 | Lower |
| Taiwan / marital-status TPR | 0.066 | monthly amount history | 0.253 | Higher; only eligible groups contribute |
| Home Credit / age selection rate | 0.442 | prior repayment history | 0.457 | Slightly higher; large in both scenarios |
| Home Credit / age TPR | 0.676 | prior repayment history | 0.689 | Slightly higher; large in both scenarios |

The direction and size of the gap changes depend on both dataset and audit attribute. For example, removing Taiwan monthly amount history reduced the age selection gap but increased the marital-status TPR gap. This highlights a performance and subgroup trade-off for these particular samples; it does not show that any feature group causes unfairness. Full per-group rates and support counts are saved as `feature_ablation_subgroup_metrics.csv` beside each dataset's ablation results and are shown in the dashboard's Feature ablation tab.

For Home Credit, removing prior-repayment history increased the gender selection-rate gap by 0.006 (95% CI 0.001–0.012) and the gender FPR gap by 0.005 (0.000–0.011). The changes in age gaps were smaller and their intervals included zero: selection rate +0.014 (−0.005–0.032), TPR +0.013 (−0.071–0.095), and FPR +0.016 (−0.004–0.035). Each interval uses 1,000 paired bootstrap replicates resampled within group and target class (seed 42); it conditions on both scenario predictions, fitted models, selected thresholds, and observed group-by-outcome counts. No multiple-comparison adjustment is applied.

### RQ3 — Are predicted probabilities calibrated?

Calibration was assessed with Brier score, log loss, expected calibration error (ECE), and reliability bins. Random Forest had lower Brier and ECE than Logistic Regression on all three test sets. ECE used 10 equal-width probability bins. No post-hoc calibration method was fitted to these baselines, and the reported metrics do not by themselves establish that probabilities are calibrated for future populations.

#### Calibration within observed groups

The saved test probabilities were also evaluated within each observed audit group for both baseline models and for each Random Forest feature-ablation scenario. The table shows the unweighted mean of the group ECE values across reportable age groups; age groups are reportable only when they meet the project rules of at least 30 rows and at least 5 events and 5 non-events. Other attributes and every group, including limited-support groups, remain in the detailed output with support flags. Each subgroup ECE uses the same 10 equal-width bins as the overall analysis.

| Dataset | Reportable age groups | Logistic Regression mean subgroup ECE | Random Forest mean subgroup ECE |
|---|---:|---:|---:|
| Give Me Some Credit | 6/6 | 0.380 | 0.057 |
| Taiwan | 5/6 | 0.226 | 0.103 |
| Home Credit | 6/6 | 0.329 | 0.084 |

Among the Random Forest scenarios, the unweighted mean age-group ECE was 0.057 for full Give Me Some Credit and 0.055 without the delinquency aggregates; 0.103 for full Taiwan, 0.121 without repayment-status history, 0.182 without monthly amount history, and 0.105 without the derived summaries; and 0.084 for full Home Credit versus 0.087 without prior repayment history. The Taiwan monthly-amount removal had the largest increase in this age-group summary. For the two baseline models, per-group 95% calibration intervals were estimated by resampling within each observed group and target class, holding the 10 equal-width ECE bins fixed. These intervals condition on the fitted models, probabilities, and observed group outcome counts; they do not include model-refit or population-shift uncertainty. Feature-ablation subgroup calibration remains descriptive without intervals, and the baseline intervals have no multiple-comparison adjustment. ECE depends on the chosen bins, while Brier score and log loss also reflect factors beyond calibration. Calibration-in-the-large is saved as mean predicted probability minus observed outcome rate, so positive values indicate average overprediction in that subgroup.

For the 18–24 age group, baseline ECE estimates and within-group 95% intervals were:

| Dataset | Logistic Regression ECE (95% interval) | Random Forest ECE (95% interval) |
|---|---:|---:|
| Give Me Some Credit | 0.491 (0.482–0.501) | 0.071 (0.054–0.110) |
| Taiwan | 0.251 (0.235–0.268) | 0.129 (0.115–0.152) |
| Home Credit | 0.450 (0.443–0.458) | 0.140 (0.135–0.145) |

This is a descriptive per-group comparison; overlapping or non-overlapping intervals are not a formal paired model test. Taiwan's age 65+ group does not meet the minimum support rule and has no interval. Other group results and support flags are retained in the saved tables.

Per-group metrics and reliability bins are saved as `subgroup_calibration_metrics.csv` and `subgroup_calibration_bins.csv`; baseline intervals are in `subgroup_calibration_confidence_intervals.csv`. Feature-scenario versions use the `feature_ablation_subgroup_calibration` filename and currently have no intervals. These outputs are available in the Credit Risk page's Performance & calibration and Feature ablation tabs.

### RQ4 — Are model explanations stable across fits?

Three-seed Random Forest explanation comparisons had mean feature-rank correlation / top-10 Jaccard overlap / attribution cosine similarity of 0.997 / 1.000 / 0.989 for Give Me Some Credit, 0.918 / 0.818 / 0.979 for Taiwan, and 0.991 / 0.768 / 0.932 for Home Credit. A second check refit Random Forests on five different stratified 70% samples of the training partition, holding the estimator seed, preprocessing, 100 held-out explanation rows, and 100-row training-only SHAP background fixed.

| Dataset | Pairwise fits | Mean feature-rank correlation | Mean top-10 Jaccard overlap | Mean attribution cosine similarity |
|---|---:|---:|---:|---:|
| Give Me Some Credit | 10 | 0.986 | 0.891 | 0.948 |
| Taiwan | 10 | 0.952 | 0.873 | 0.933 |
| Home Credit | 10 | 0.988 | 0.855 | 0.918 |

The rankings and signed attribution patterns were similar across these resamples, while top-10 overlap was lower than the rank correlations, especially for Home Credit. For Home Credit, preprocessing was fit once on the full training partition and held fixed so category encoding and feature names stayed identical; this isolates classifier sensitivity to row resampling and does not include preprocessing-fit uncertainty. These checks do not establish stability across new populations, time periods, or datasets. SHAP values describe model associations and are not causal explanations.

### RQ5 — What happens when feature groups are removed?

The controlled ablations are summarized below. Thresholds were selected on validation data for each scenario, then applied to the test split. This makes the reported changes descriptive comparisons, not causal effects.

| Dataset | Random Forest feature scenario | Predictors | Test threshold | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|
| Give Me Some Credit | Full | 14 | 0.40 | 0.4102 | 0.8439 | 0.3462 |
| Give Me Some Credit | Without two delinquency aggregates | 12 | 0.40 | 0.4074 | 0.8422 | 0.3418 |
| Give Me Some Credit | Without total open-credit accounts | 13 | 0.40 | 0.4109 | 0.8440 | 0.3473 |
| Give Me Some Credit | Without dependents flag | 13 | 0.40 | 0.4141 | 0.8457 | 0.3480 |
| Taiwan | Full | 23 | 0.45 | 0.5316 | 0.7568 | 0.5187 |
| Taiwan | Without repayment-status history | 15 | 0.35 | 0.4547 | 0.7082 | 0.4265 |
| Taiwan | Without monthly amount history | 10 | 0.30 | 0.4573 | 0.6987 | 0.4151 |
| Taiwan | Without two derived summaries | 21 | 0.45 | 0.5272 | 0.7551 | 0.5168 |
| Home Credit | Full | 199 | 0.25 | 0.3081 | 0.7614 | 0.2371 |
| Home Credit | Without 75 prior-history features | 124 | 0.25 | 0.2910 | 0.7450 | 0.2224 |

Paired bootstrap intervals compare each reduced-feature scenario with its full-feature model on the same outcome-stratified test-row resamples. Differences below are ablation minus full-model F1; thresholds were selected separately on validation data and held fixed during resampling.

| Dataset | Removed feature group | F1 difference | Paired 95% bootstrap interval |
|---|---|---:|---:|
| Give Me Some Credit | Delinquency aggregates | −0.003 | −0.010 to +0.004 |
| Give Me Some Credit | Open-account aggregate | +0.001 | −0.007 to +0.008 |
| Give Me Some Credit | Dependents indicator | +0.004 | −0.003 to +0.010 |
| Taiwan | Repayment-status history | −0.077 | −0.093 to −0.058 |
| Taiwan | Monthly amount history | −0.074 | −0.092 to −0.056 |
| Taiwan | Derived payment summaries | −0.004 | −0.013 to +0.004 |
| Home Credit | Prior repayment history | −0.017 | −0.024 to −0.011 |

On these splits, all Give Me Some Credit and derived-summary F1 intervals include zero. Removing Taiwan repayment-status or monthly-amount history, and removing Home Credit prior-history features, reduced F1 in the paired test-row comparisons. Removing Taiwan monthly-amount history also increased Brier score by 0.058 and ECE by 0.075; removing Home Credit prior history increased each by about 0.002. These are conditional, metric-specific comparisons with no multiple-comparison adjustment; they describe the saved test splits and do not establish causal feature effects or performance on future populations.

### RQ6 — What trade-offs appear across performance, calibration, fairness, and explanation stability?

Home Credit shows a metric trade-off: Random Forest had higher F1 (0.3081 vs. 0.2766) and lower Brier (0.0750 vs. 0.1933) and ECE (0.0791 vs. 0.3249), while Logistic Regression had higher ROC-AUC (0.7695 vs. 0.7614) and PR-AUC (0.2578 vs. 0.2371). Group-rate gaps remain material for some observed groups. Explanation ranks were broadly stable across training-row resamples, although top-10 overlap was lower than rank correlation. No single model is best on every measure, and the analysis does not select a lending policy.

## Application-only thin-file research prototype

The dashboard includes an interactive Home Credit application-only Random Forest that scores a single applicant from fields recorded at application time. It excludes linked bureau, prior-application, installment, POS-cash, and credit-card history predictors. The form derives the same income, credit, goods-price, and employment ratios used during training. It shows a research-only YES/NO result for the requested amount by comparing calibrated risk with the validation-selected threshold. The result explains its threshold comparison and shows the strongest SHAP factors, affordability ratios, and asset-ownership cues for separate human verification. This is not a validated lender approve/decline policy and it does not predict a common horizon across the three datasets.

The model uses 20 application predictors and the existing 215,257-row training partition. A sigmoid probability calibration is fitted on half of the validation partition; the classification threshold is selected on the other half by maximum F1, and final metrics are measured on the untouched 61,503-row test partition. The selected threshold was 0.10. Test metrics were ROC-AUC 0.650, PR-AUC 0.137, precision 0.148, recall 0.404, F1 0.216, Brier 0.073, and ECE 0.012. Among the 434 test applicants with zero counts across all five linked-history tables (32 positive outcomes), ROC-AUC was 0.657 and Brier score was 0.067. These subgroup estimates have no confidence intervals and are imprecise because the no-linked-history subset is small.

The application-only model's held-out gender selection-rate, TPR, and FPR gaps were 0.067 (95% CI 0.059–0.074), 0.091 (0.065–0.117), and 0.058 (0.050–0.064). Its age-group gaps were 0.315 (0.292–0.340), 0.440 (0.357–0.530), and 0.298 (0.273–0.323), respectively. These use 1,000 within-group bootstrap replicates (seed 42) and condition on this fitted model, the selected threshold, and observed group outcomes. The age-group TPR gap is substantial. The applicant form's probability, YES/NO classification, and local SHAP explanation are descriptive outputs from this research model. Its F1-selected threshold is not a lending-policy cutoff, and no safe loan-amount policy is learned from the supplied dataset. Local, time-relevant repayment outcomes and an explicit lender policy would be needed before drawing lending conclusions.

## Cross-country study: Bondora loans

### Purpose

The three datasets above each describe one population, so they cannot show whether a credit model still works in a country it was not trained on. Bondora, a peer-to-peer lending platform, publishes loans from several countries in one format with one default definition. This study uses them to answer two further questions:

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

## Data and evaluation protocol: first three datasets

| Dataset | Observations and target | Geography supported by the supplied source | Split and predictors |
|---|---|---|---|
| Give Me Some Credit | 150,000 training rows; 10,026 positive labels (6.68%); serious delinquency/financial distress within two years | Not identified in the supplied competition files | Stratified 105,000 / 15,000 / 30,000 train/validation/test; 14 final predictors |
| Taiwan Default of Credit Card Clients | 30,000 cardholders; next-month default target | Taiwan | Stratified 21,000 / 3,000 / 6,000; 23 predictors after four behavior-summary features |
| Home Credit Default Risk | 307,511 labeled applications; 24,825 positive labels (8.07%); payment difficulty on the sampled loan | Not established by the supplied competition files | Stratified 215,257 / 30,751 / 61,503; 199 predictors, including 75 application-time-safe history aggregates |

Give Me Some Credit has missing `MonthlyIncome` (29,731 rows) and `NumberOfDependents` (3,924 rows). The Home Credit application table has substantial missingness; preprocessing was fit within the training pipeline. Home Credit prior-history tables were aggregated in chunks with relative-date checks to exclude information after the application time; 305,311 of 307,511 labeled applicants matched the aggregated history, leaving 2,200 without a match. The Taiwan source reports no missing values. Source and split hashes, row counts, class counts, feature counts, software versions, and experiment settings are recorded in each dataset's `completion_run/run_manifest.json`.

All models use independent dataset-specific splits. The threshold search selected a validation F1 threshold and froze it for the test evaluation. Performance confidence intervals use 1,000 outcome-stratified test-row bootstrap replicates (seed 42) and condition on the fitted model, selected threshold, and observed test class counts. They do not include refitting, threshold-selection, or population-shift uncertainty. Fairness intervals use 1,000 within-group bootstrap replicates. Project reporting eligibility is at least 30 rows per group and at least 5 positive and negative cases for TPR/FPR; this is a reporting rule, not a guarantee of statistical or legal sufficiency.

## Held-out model comparison

| Dataset | Model | Threshold | F1 | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| Give Me Some Credit | Logistic Regression | 0.50 | 0.2834 | 0.8007 | 0.3210 | 0.1808 | 0.3481 |
| Give Me Some Credit | Random Forest | 0.40 | 0.4102 | 0.8439 | 0.3462 | 0.0594 | 0.0525 |
| Taiwan | Logistic Regression | 0.50 | 0.5072 | 0.7507 | 0.5061 | 0.1922 | 0.2153 |
| Taiwan | Random Forest | 0.45 | 0.5316 | 0.7568 | 0.5187 | 0.1541 | 0.1013 |
| Home Credit | Logistic Regression | 0.50 | 0.2766 | 0.7695 | 0.2578 | 0.1933 | 0.3249 |
| Home Credit | Random Forest | 0.25 | 0.3081 | 0.7614 | 0.2371 | 0.0750 | 0.0791 |

The Random Forest F1 95% intervals are 0.394–0.427 for Give Me Some Credit, 0.511–0.552 for Taiwan, and 0.300–0.316 for Home Credit. Paired intervals below estimate the Random Forest minus Logistic Regression metric difference using the same outcome-stratified test-row resamples for both models. Positive differences favor Random Forest for F1, ROC-AUC, and PR-AUC; negative differences favor it for Brier score and ECE, where lower values are better.

| Dataset | Metric | Difference (RF − LR) | Paired 95% bootstrap interval |
|---|---|---:|---:|
| Give Me Some Credit | F1 | +0.127 | +0.112 to +0.142 |
| Give Me Some Credit | ROC-AUC | +0.043 | +0.034 to +0.052 |
| Give Me Some Credit | PR-AUC | +0.025 | +0.010 to +0.042 |
| Give Me Some Credit | Brier score | −0.121 | −0.123 to −0.120 |
| Give Me Some Credit | ECE | −0.296 | −0.297 to −0.294 |
| Taiwan | F1 | +0.024 | +0.010 to +0.039 |
| Taiwan | ROC-AUC | +0.006 | −0.005 to +0.017 |
| Taiwan | PR-AUC | +0.013 | −0.009 to +0.033 |
| Taiwan | Brier score | −0.038 | −0.041 to −0.035 |
| Taiwan | ECE | −0.114 | −0.119 to −0.108 |
| Home Credit | F1 | +0.031 | +0.025 to +0.038 |
| Home Credit | ROC-AUC | −0.008 | −0.012 to −0.004 |
| Home Credit | PR-AUC | −0.021 | −0.029 to −0.012 |
| Home Credit | Brier score | −0.118 | −0.120 to −0.117 |
| Home Credit | ECE | −0.246 | −0.247 to −0.245 |

Each interval uses 1,000 paired bootstrap replicates (seed 42), stratified within the observed test outcome classes, with both validation-selected thresholds frozen. These intervals condition on the fitted models and observed class counts; they do not include refitting, threshold-selection, or population-shift uncertainty. No multiplicity adjustment is applied across metrics or datasets, so treat the intervals as metric-specific evidence rather than a single confirmatory test.

## Subgroup support and selected Random Forest gaps

The table reports max-minus-min gaps among eligible groups. Taiwan education gaps are based on only the eligible codes and omit categories with insufficient support. Rates are rounded to three decimals.

| Dataset / attribute | Eligible groups | Selection-rate gap (95% CI) | TPR gap (95% CI) | FPR gap (95% CI) |
|---|---:|---:|---:|---:|
| Give Me Some Credit / age | 6/6 | 0.139 (0.128–0.170) | 0.226 (0.155–0.317) | 0.097 (0.086–0.131) |
| Give Me Some Credit / dependents | 3/3 | 0.039 (0.030–0.047) | 0.050 (0.013–0.118) | 0.026 (0.018–0.033) |
| Taiwan / sex | 2/2 | 0.022 (0.003–0.046) | 0.009 (0.001–0.067) | 0.020 (0.002–0.042) |
| Taiwan / age | 5/6 | 0.094 (0.061–0.147) | 0.139 (0.085–0.298) | 0.058 (0.034–0.114) |
| Taiwan / marital status | 3/4 | 0.027 (0.007–0.140) | 0.066 (0.013–0.360) | 0.062 (0.007–0.183) |
| Taiwan / education | 4/7 selection; 3/7 TPR; 4/7 FPR | 0.212 (0.132–0.282) | 0.093 (0.046–0.620) | 0.117 (0.058–0.186) |
| Home Credit / gender | 2 identified categories | 0.057 (0.051–0.064) | 0.065 (0.039–0.096) | 0.045 (0.038–0.051) |
| Home Credit / age | 6/6 | 0.442 (0.421–0.463) | 0.676 (0.579–0.753) | 0.406 (0.383–0.428) |

Limited-support categories include Taiwan age 65+ (n=19), education codes 0, 4, and 6 (n=2, 26, and 9), education code 5 with only three positive cases, and marital-status code 0 (n=7). Home Credit's `XNA` gender category has only two test records and is not compared. Group labels and categories reflect the supplied datasets; they should not be equated with a complete protected-class audit.

## Global and local explanations

The largest mean absolute SHAP features for the Random Forest models were:

| Dataset | Top features (mean absolute SHAP, descending) |
|---|---|
| Give Me Some Credit | `RevolvingUtilizationOfUnsecuredLines` (0.0363), `TotalDelinquencyCount` (0.0292), `age` (0.0157), `DebtRatio` (0.0156), `SevereDelinquencyCount` (0.0130) |
| Taiwan | `PAY_0` (0.0373), `MaximumReportedDelayLevel` (0.0309), `BehavioralDelinquencyMonths` (0.0286), `LIMIT_BAL` (0.0281), `BILL_AMT1` (0.0161) |
| Home Credit | `MEAN_EXTERNAL_SCORE` (0.0204), `EXT_SOURCE_2` (0.0106), `EXT_SOURCE_3` (0.0093), `CREDIT_TO_GOODS_RATIO` (0.0056), `EXT_SOURCE_1` (0.0055) |

Sampled per-row SHAP contributions are saved under each dataset's `completion_run` explanation outputs and are available in the Credit Risk page. A contribution indicates how a feature moves that fitted model's output relative to its SHAP baseline for that example; it is not a causal effect or an individual credit recommendation.

## Answers and scope limits

- The models can rank risk signals in these historical datasets, with performance differences across datasets and metrics.
- Behavior-history features improved some held-out metrics in the tested ablations, particularly Home Credit and Taiwan; the evidence does not validate mobile-wallet, telecom, or utility data.
- Subgroup gaps were assessed for the full baselines, predefined Random Forest ablations, and the application-only prototype. Only observed attributes were available and sparse groups remain limited. Home Credit prototype and prior-history-ablation gap intervals are conditional on the fixed fitted models and held-out sample; they do not establish fairness for future applicants.
- Overall and group-level calibration were measured for the first three datasets. No post-hoc calibration was applied to their baselines; the Home Credit prototype and the Bondora models were calibrated on validation data. Future-population calibration is unknown.
- Models trained on other countries performed clearly worse in Estonia, Finland, and Spain. Local outcome data are needed before a model is used in a new country.
- Thin-file borrowers, defined as new Bondora customers, had higher false-positive rates in every cross-country test. This was measured on one platform and was not resolved by recalibration or local retraining.
- Random Forest explanation stability was checked across three estimator seeds and five stratified training-row resamples. The resampling analysis holds the estimator seed and preprocessing fixed; it does not measure new split, time-period, population, or model-class variability.
- Results are not pooled across datasets and do not support worldwide coverage, causal claims, a lending-policy recommendation, or production deployment.

## Sources and reproducibility

- Give Me Some Credit target and competition context: [Kaggle competition data page](https://www.kaggle.com/c/GiveMeSomeCredit/data).
- Taiwan dataset population, target, and dataset details: [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients%2Bdataset).
- Home Credit competition and source tables: [Kaggle Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk).
- Bondora loans: public Bondora loan data file (`LoanData.csv`) obtained from Kaggle, with defaults recorded until 23 May 2024. The raw file remains outside the repository.
- National income: [World Bank GNI per capita in current local currency, NY.GNP.PCAP.CN](https://data.worldbank.org/indicator/NY.GNP.PCAP.CN).
- Bondora results are stored in `outputs/credit_risk/bondora/`: `audit/` (data checks), `country_transfer/` (RQ7 performance), `transfer_fairness_shap/` (RQ7 fairness and SHAP), and `local_adaptation/` (RQ8). They are reproduced with the `bondora.audit`, `experiments.cr_country_transfer`, `experiments.cr_transfer_fairness_shap`, and `experiments.cr_local_adaptation` modules of `backend.src.credit_risk`, run with `python -m`.
- For the first three datasets, model comparisons, bootstrap intervals, subgroup fairness and calibration summaries, feature-ablation results, SHAP tables, three-seed stability outputs, five-resample explanation-stability outputs, and run manifests are stored in `outputs/credit_risk/` under each dataset's `completion_run/` folder. The source archives remain outside the repository.
