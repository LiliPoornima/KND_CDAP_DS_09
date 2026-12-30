# Experiment 04 · Supervised fidelity and XAI

Release 04.3 uses the four frozen Batch 02 profiles. The nearest centroid remains
authoritative. The supervised model estimates which profile that rule assigns.
These results measure reproducibility of a learned partition, with no repayment
outcomes or independent ground truth about inclusion needs.

## Reproduction

Run after Batch 02 from the repository root. The run used Python 3.13.7, pandas
2.3.2, NumPy 2.3.3, scikit-learn 1.7.2, SHAP 0.54.1, SciPy, joblib, matplotlib,
threadpoolctl and pytest. Regeneration replaces Batch 03 exports. Load only
locally generated trusted joblib files.

```powershell
$env:OMP_NUM_THREADS='1'
python -m scripts.financial_inclusion.experiment_04.supervised
python -m scripts.financial_inclusion.experiment_04.evaluate
python -m scripts.financial_inclusion.experiment_04.xai
python -m pytest tests/financial_inclusion/experiment_04 -q -p no:cacheprovider
```

All 12 Experiment 04 tests passed. Aggregate files are in
outputs/financial_inclusion/experiment_04/batch03. Local model files, out-of-fold
predictions, background IDs, evaluation IDs, SHAP arrays and holdout predictions
remain under data/financial_inclusion/experiment_04/batch03, excluded from Git.
Fold predictions are integer indices in selection.json class order.

## Selection and validation

The five unweighted dimension scores alone reproduced the development labels
by direct assignment. All estimators used identical shuffled stratified folds
(seed 42, 10,000 validation rows each). The logistic and neural pipelines fit
scalers inside each fold. Compare mean macro-F1, preferring logistic regression
within 0.001 of the best. Fixed configurations are in supervised.candidates.
The selection and model hashes were saved before evaluating the holdout.

| Candidate | CV macro-F1 ± SD | Test macro-F1 | Test errors |
| --- | ---: | ---: | ---: |
| Multinomial logistic, C=100 | .99945 ± .00032 | .99964 | 3 |
| Random forest, 120 trees | .99908 ± .00032 | .99889 | 9 |
| Histogram gradient boosting | .99879 ± .00014 | .99914 | 7 |
| ReLU MLP, 32 and 16 units | .99823 ± .00062 | .99953 | 4 |

Nearest-centroid boundaries are linear because the common squared input norm
cancels when comparing distances. High logistic fidelity is therefore expected.
The selected model matched 8,522/8,525 (Wilson 95% interval 99.897–99.988%).
One P01 became P00 and two P03 became P02. Confusion rows are direct assignments,
columns are predictions. See fold_metrics.csv, holdout.csv, per_class.csv and
confusion_logistic.csv. No further model choice used these results. The holdout
has now been evaluated and should not guide tuning.

The explanation gate requires macro-F1 ≥ .90, recall ≥ .80 in each class,
macro-F1 drop ≤ .01 versus CV, additivity error ≤ 1e-6 and at least two of
three leading dimensions retained per class. This limits large fidelity drops
and unstable evidence. Passing permits supplementary explanations only.

## Interpretation

SHAP LinearExplainer used independent masking with 100 stratified development
rows per background (seeds 42–46). Evaluation used 1,000 fixed holdout rows
stratified by direct profile. importance.csv averages absolute contributions
over all sampled rows separately for each class output. The four beeswarms
show direction and spread. Safety ranked first for each class. The top three
sets matched across backgrounds. Maximum additivity error was 5.69e-14 or less.
Changing the background can still change individual explanations. Independent
masking ignores correlations such as access and usage.

Use backend.src.financial_inclusion.experiment_04.explain.explain_assessment
with the answers, parsed Batch 02 model.json and parsed Batch 03 linear_shap.json.
The latter contains scaler-adjusted weights and the seed 42 background mean.
For each feature the exact independent linear contribution equals its coefficient
times the difference from that mean. The sum plus the baseline recovers the
assigned class logit. A positive value raises that logit, without necessarily
raising softmax probability. No causal or credit interpretation follows.

The officer result includes two centroid distances, signed differences, squared
distance components and up to three strongest SHAP contributions. Score inputs
to evidence are fractions. The parent assessment displays points. On missing
explanations or disagreement, retain direct evidence and check the diagnostic
status. Partial answers produce no profile. All 8,525 portable predictions were
checked against the fitted pipeline. The three disagreements suppressed SHAP.

## Coverage

subgroups.csv reports unweighted retention from the raw frame and holdout
agreement, means and SD by economy, region and demographic category. prevalence.csv
shows direct profile shares. Retain groups with at least 30 test rows and show
profile shares only with at least 10 observations on each side. Wilson intervals
are descriptive and ignore survey design. Suppression limits sparse comparisons
and cannot guarantee anonymity. See Batch 01 for groups with no eligible rows.
Retention was 34.6% in income quintile 1 versus 46.5% in quintile 5. High agreement
does not establish fairness or external validity. The same 75 economies appear
in development and evaluation. No external applicant validation was performed.
