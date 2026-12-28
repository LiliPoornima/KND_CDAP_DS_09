# Credit Risk Research: Component 1 Completion Plan

## Research scope

The study tests five types of past-behaviour data, one at a time, for **thin-file borrowers**, meaning applicants with no credit bureau record. For each type, it measures prediction, calibration, fairness and SHAP explanation stability separately for these borrowers. It uses the public Home Credit Default Risk dataset, so its claims are limited to the people in that dataset.

**Main contribution:** the first experiment to measure all four checks, data type by data type, for thin-file borrowers separately. It is turned into an officer tool that marks each reason as stable or as "check by hand".

- **Home Credit** is the only dataset. Its target is payment difficulty on early instalments of a sampled loan. Its linked tables give the five data types: credit bureau records, previous applications, instalment payments, store and cash loans, and credit card use.

Home Credit contains no mobile-wallet, telecom, utility-payment, or other direct alternative-data feeds, so repayment-behaviour features should be described as proxies.

**Scope change (December 2026):** two earlier benchmark datasets, Give Me Some Credit and Taiwan Default of Credit Card Clients, and a cross-country study on Bondora loans were removed to keep the study focused on thin-file borrowers. Their code and results remain in the Git history. A second Home Credit dataset (2024) may be added later as a check.

## Existing work confirmed

- Held-out Logistic Regression and Random Forest results are available for Home Credit, with validation-selected thresholds, calibration summaries, and performance uncertainty intervals.
- The completed analyses include supported-group fairness and calibration audits, subgroup results for the feature ablation, SHAP explanations, three-seed and training-row-resampling stability checks, and a reproducibility manifest. `run_inspection.py` runs the saved-split analyses.
- The raw dataset archives are outside the repository. Large or licensed raw data is not copied into Git.

## Dataset audit observations

- **Home Credit:** the archive's `application_train.csv` has 307,511 rows and 122 columns, with 282,686 target-zero and 24,825 target-one applications (8.07%). It contains `CODE_GENDER` and `DAYS_BIRTH`; the `XNA` gender category has only four records and cannot support a reliable standalone subgroup conclusion. Sixty-seven columns contain missing values (9,152,465 missing cells overall). The archive also has linked history tables; they require application-time-safe aggregation before model use.

## Completed work

| Area | Result |
|---|---|
| Home Credit models | Logistic Regression: F1 0.2766, ROC-AUC 0.7695, PR-AUC 0.2578, Brier 0.1933. Random Forest: F1 0.3081, ROC-AUC 0.7614, PR-AUC 0.2371, Brier 0.0750 |
| Prior-history features | 75 features from six linked tables, using only information available at application time. Removing them lowered Random Forest F1 to 0.2910 and ROC-AUC to 0.7450 |
| Main study (behaviour ablation) | Four models. LightGBM with all features: ROC-AUC 0.781, and 0.768 for the 8,776 thin-file test applicants. Past behaviour adds +0.025 for thin-file borrowers and +0.015 for others. Store and cash loans, instalments and previous applications help thin-file borrowers most |
| Thin-file fairness | With 30% flagged, 35.5% of thin-file borrowers who repaid were flagged, against 24.8% of others (LightGBM). Age gaps stay large |
| Explanation stability | Rankings agree across refits (0.95); top 10 overlap 0.84 for thin-file borrowers and 0.68 for others |
| Officer tool models | LightGBM, application only: ROC-AUC 0.702. With past behaviour: 0.730 (thin-file 0.728), ECE 0.003 |
| Fairness (baselines) | Rates and 95% intervals by age and gender for both baselines and the ablation |
| Calibration | Overall and within groups, with 95% intervals for the baselines |
| Explainability | Global and per-applicant SHAP, with stability checked over three seeds and five training resamples |

The [final report](credit_risk_final_report.md) gives the full results and limits.

## Dashboard

- **Home page, Credit Risk:** five tabs: Assess an applicant, Which data helps?, How reliable is it?, Is it fair?, and Why? (SHAP) (`frontend/components/credit_risk_assessment.py` and `credit_risk_results.py`).
- **Credit Risk page:** detailed Home Credit tables, feature ablation, and the final report (`frontend/pages/1_Credit_Risk.py`).

Both read saved results. The applicant form fits its two models (with and without past behaviour, each with 5 refits) once from the saved Home Credit splits, which takes about a minute.

## How to reproduce

Run from the repository root with `python -m backend.src.credit_risk.<module>`.

| Module | Output |
|---|---|
| `experiments.run_inspection --home-credit-archive <home-credit-default-risk.zip>` | Home Credit splits and baselines |
| `experiments.run_inspection --run-extended-analysis` | Feature ablation and three-seed explanation stability |
| `experiments.run_inspection --complete-uncertainty-review` | Performance intervals and subgroup support |
| `experiments.run_inspection --complete-group-calibration-review` | Calibration within groups |
| `experiments.run_inspection --complete-explanation-resampling-review` | Explanation stability across resamples |
| `experiments.cr_behaviour_ablation` | Main study: data types one at a time, four models, thin-file results (about one hour) |
| `experiments.cr_form_model_results` | Results of the two officer tool models |
| `experiments.write_manifests --home-credit-source <home-credit-default-risk.zip>` | Home Credit run manifest |

## Ownership and change boundary

Changes are limited to `backend/src/credit_risk/`, its tests, credit-risk data and output folders, the credit-risk frontend files, and credit-risk documentation. Do not modify other members' files.

## Next items

- If there is time: repeat the main study on the 2024 Home Credit dataset as a check.
