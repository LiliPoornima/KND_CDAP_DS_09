# Credit Risk Research: Component 1 Completion Plan

## Research scope

The study evaluates fairness-aware and explainable credit-risk methods on two public datasets: Home Credit and Bondora. Its broader motivation is global financial inclusion, but its empirical claims are limited to the populations in those datasets.

**Main contribution:** accuracy, calibration, fairness, and explanation stability are evaluated together, and the value of each behavioural feature group is measured. The cross-country study is a supporting extension.

- **Home Credit** is the main dataset. Its target is payment difficulty on early installments of a sampled loan, and it supplies related prior-history tables. It supports the model comparison, calibration, fairness, explainability, and application-only thin-file work.
- **Bondora** covers loans from Estonia, Finland, and Spain with one default definition. It supports the cross-country study and identifies customers who are new to the platform.

The two datasets have different targets and are never pooled. Neither contains mobile-wallet, telecom, utility-payment, or other direct alternative-data feeds, so repayment-behaviour features should be described as proxies.

**Scope change (December 2026):** two earlier benchmark datasets, Give Me Some Credit and Taiwan Default of Credit Card Clients, were removed to keep the study focused. Neither identified thin-file borrowers. Their code and results remain in the Git history.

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
| Feature-group study | Logistic Regression, Random Forest, and LightGBM. Behavioural data raised ROC-AUC by 0.016 to 0.020; LightGBM reached 0.781. Five groups added and removed one at a time |
| Explanations across models | Stable when a model type is refitted (top-10 overlap 0.67 to 0.79); weak agreement between Logistic Regression and tree models (0.06 or less) |
| Thin-file (application-only) model | ROC-AUC 0.650, PR-AUC 0.137, F1 0.216, Brier 0.073, ECE 0.012 on 61,503 test applicants. Estimates above 30% are rare and not reliable |
| Fairness | Rates and 95% intervals by age and gender, for both baselines, the ablation, and the thin-file model |
| Calibration | Overall and within groups, with 95% intervals for the baselines |
| Explainability | Global and per-applicant SHAP, with stability checked over three seeds and five training resamples |
| Extension: cross-country study | Home-country and unseen-country models for Estonia, Finland, and Spain, with fairness, SHAP, and local adaptation |

The [final report](credit_risk_final_report.md) gives the full results and limits.

## Dashboard

- **Home page, Credit Risk:** key results, the applicant assessment form, model results, fairness, explainability, and the cross-country study (`frontend/components/credit_risk_assessment.py`, `credit_risk_results.py`, and `credit_risk_cross_country.py`).
- **Credit Risk page:** detailed Home Credit tables, feature ablation, the cross-country study, and the final report (`frontend/pages/1_Credit_Risk.py`).

Both read saved results. The applicant form fits its model once from the saved Home Credit splits.

## How to reproduce

Run from the repository root with `python -m backend.src.credit_risk.<module>`.

| Module | Output |
|---|---|
| `experiments.run_inspection --home-credit-archive <home-credit-default-risk.zip>` | Home Credit splits and baselines |
| `experiments.run_inspection --run-extended-analysis` | Feature ablation and three-seed explanation stability |
| `experiments.run_inspection --complete-uncertainty-review` | Performance intervals and subgroup support |
| `experiments.run_inspection --complete-group-calibration-review` | Calibration within groups |
| `experiments.run_inspection --complete-explanation-resampling-review` | Explanation stability across resamples |
| `experiments.cr_feature_group_study` | Feature groups, LightGBM, and explanations across models |
| `experiments.cr_application_model_results` | Thin-file model results |
| `bondora.audit` | Bondora data checks |
| `experiments.cr_country_transfer` | Cross-country performance |
| `experiments.cr_transfer_fairness_shap` | Cross-country fairness and SHAP |
| `experiments.cr_local_adaptation` | Adaptation with local loans |
| `experiments.write_manifests --home-credit-source <home-credit-default-risk.zip>` | Home Credit run manifest |

## Ownership and change boundary

Changes are limited to `backend/src/credit_risk/`, its tests, credit-risk data and output folders, the credit-risk frontend files, and credit-risk documentation. Do not modify other members' files.

## Next items

- Improve the thin-file model so that very high estimates are reliable, then update its reported results.
- Record the Kaggle page and licence name for the Bondora data.
