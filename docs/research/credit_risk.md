# Credit Risk Research: Component 1 Summary

## Research scope

The study tests five types of behavioural data, one at a time, for **thin-file borrowers**, meaning applicants with no credit bureau record. For each type, it measures prediction, calibration, fairness and SHAP explanation stability separately for these borrowers. The tool and the research are not tied to one country.

**Main contribution:** the first experiment to measure all four checks, data type by data type, for thin-file borrowers separately, on a split by time. It is turned into an officer tool that marks each reason as stable or as "check by hand".

- **Main dataset:** Home Credit – Credit Risk Model Stability (Kaggle, 2024). Its target is payment difficulty on a consumer loan. Its linked tables give the five data types: credit bureau records, previous applications, instalment payments, tax registry and bank accounts.
- **Time split:** training weeks 32–52, validation weeks 53–60, test weeks 61–91. Weeks 0–31 are left out, because bureau data was collected incompletely and payment fields begin in week 32.

The dataset has no mobile-wallet, telecom or utility-payment data. Tax-registry and bank-account records are the closest to alternative data.

**Scope changes (December 2026):**

- Give Me Some Credit, Taiwan Default of Credit Card Clients and the cross-country study on Bondora loans were removed. Their code and results remain in the Git history.
- The earlier Home Credit Default Risk dataset (2018) is kept in the repository, with its code, outputs and tests, but no model or page uses it. The paper and report mention it only as a short supporting note.

## Data

| Item | Value |
|---|---|
| Applications in the dataset | 1,526,659 (3.14% payment difficulty) |
| Applications used (weeks 32–91) | 954,421 |
| Training | 516,598, of which 27,415 thin-file |
| Validation | 146,177, of which 6,386 thin-file |
| Test | 291,646, of which 10,526 thin-file (316 with payment difficulty) |
| Features | 268: 68 application, 58 bureau, 50 previous applications, 73 instalments, 9 tax, 10 bank accounts |

Two data fixes: only the tax source present in both training and test is used, and the bank-account table that starts in week 54 is left out.

## Methods

- **Feature sets (13):** application only, conventional, full, and each data type added to the conventional set or removed from the full set.
- **Models:** LightGBM on all 13 sets; logistic regression, random forest and XGBoost on application only, conventional and full. Settings chosen from 42 candidates by validation ROC-AUC. Early stopping on validation; Platt calibration on validation.
- **Checks:** ROC-AUC; ECE, Brier score and mean bias; false-positive rate gaps (thin-file against others, age, gender) at a threshold that flags 30% of validation applicants; SHAP stability across 5 refits on 70% samples.
- **Uncertainty:** paired stratified bootstrap, 1,000 resamples, seed 42.

## Main results

| Area | Result |
|---|---|
| Prediction, all features | LightGBM ROC-AUC 0.852 overall, 0.763 thin-file, 0.855 with a bureau record. XGBoost 0.852 / 0.763; random forest 0.831 / 0.755; logistic regression 0.830 / 0.744 |
| Gain from behavioural data (LightGBM) | +0.096 for borrowers with a record; +0.015 for thin-file borrowers, not significant |
| Which data type | Only previous applications helped thin-file borrowers (+0.012, 0.001–0.024). Bureau, previous applications and instalments helped others. Tax and bank records made no measurable difference |
| Why so little for thin-file | 70.3% of thin-file test applicants had no record of the other four types |
| Calibration | Thin-file ECE 0.010 or less. All models overestimate risk by about 1.3 points, because payment difficulty fell from 4.5% (validation) to 2.7% (test) |
| Fairness | Thin-file borrowers who repaid went from being flagged 12 points less often than others to 8 points more often (LightGBM), because "no record" became a risk signal |
| Explanation stability | Rank correlation 0.91 or higher for every feature set; top-10 overlap 0.75–1.00 |
| Officer tool models | Application only: ROC-AUC 0.675 (thin-file 0.724). With past records: 0.816 (thin-file 0.760), thin-file ECE 0.008 |

The [final report](credit_risk_final_report.md) and the [paper](credit_risk_paper.md) give the full results and limits.

## Dashboard

- **Home page, Credit Risk:** five tabs: Assess an applicant, Which data helps?, How reliable is it?, Is it fair?, and Why? (SHAP) (`frontend/components/credit_risk_assessment.py` and `credit_risk_results.py`).
- **Credit Risk page** (`frontend/pages/1_Credit_Risk.py`): the same assessment for the sidebar. The old 2018 page is kept in `frontend/components/archive/` but is not linked.

Both read saved results from `outputs/credit_risk/home_credit_2024/`. The form loads its two models from `data/credit_risk/home_credit_2024/processed/form_models.joblib`, and refits them from the saved splits if the file is missing or out of date.

## How to reproduce

1. Download the competition zip from Kaggle and put it at `data/credit_risk/home_credit_2024/raw/home-credit-credit-risk-model-stability.zip`. The raw and processed data folders are not committed.
2. Run from the repository root with `python -m backend.src.credit_risk.<module>`:

| Module | Output |
|---|---|
| `home_credit_2024.data_loader` | Training, validation and test splits in `data/credit_risk/home_credit_2024/processed/` |
| `experiments.cr_tune_models` | `outputs/credit_risk/home_credit_2024/tuning/` (stops and resumes safely) |
| `experiments.cr_behaviour_ablation` | Main study: `outputs/credit_risk/home_credit_2024/behaviour_ablation/` |
| `experiments.cr_form_model_results` | Officer tool models: `outputs/credit_risk/home_credit_2024/form_models/` |

Each experiment has a `--dataset` option. The default is `home_credit_2024`.

## Ownership and change boundary

Changes are limited to `backend/src/credit_risk/`, its tests, credit-risk data and output folders, the credit-risk frontend files, and credit-risk documentation. Do not modify other members' files.

## Next items

- Check the paper's references and fill in the author and acknowledgment details.
- Future work: data that thin-file borrowers are more likely to have (mobile money, utilities), models that do not penalise missing records, and other lenders and countries.
