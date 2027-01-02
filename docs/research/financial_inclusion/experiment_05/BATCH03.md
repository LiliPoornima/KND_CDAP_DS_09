# Batch 03 · Predicting reported help

## Development selection

Seed 42 and identical five folds. folds.csv gives each validation result.
cv.csv pools out-of-fold predictions. Candidate settings are in train.py.

| Candidate | Short ROC-AUC | Rich ROC-AUC | Rich Brier |
|---|---:|---:|---:|
| Prior / majority | .500 | .500 | .2493 |
| Logistic regression | .635 | .660 | .2292 |
| Random forest | .634 | .657 | .2299 |
| Histogram gradient boosting | .635 | .658 | .2295 |
| Early-stopping MLP | .633 | .655 | .2305 |

Use Brier loss for probability quality. Prefer logistic within .003 of the
minimum. Rich logistic won directly (fold ROC-AUC SD .0095). The MLP was a
nonlinear benchmark. Keep the native logistic probability because ten-bin
out-of-fold expected calibration error was .0054. No post-hoc recalibration
or holdout tuning was applied. Calibration of individuals is not assured.

Require development ROC-AUC ≥ .60 and Brier improvement > .005 over the prior.
Choose the narrowest symmetric abstention band giving ≥ .65 balanced accuracy
and ≥ .30 coverage in pooled validation before the phone safeguard. policies.csv
selected width .10, covering 68.2% at .657 balanced accuracy. Separately exclude
phone groups below .55 development balanced accuracy (phone_cv.csv). Owners
achieved .591 and nonowners .529. These exploratory safeguards were set from
development evidence before holdout evaluation. They do not guarantee .65
balanced accuracy after combining filters. Only owners receive estimates.
A direct report takes priority and an explicit refusal suppresses inference.

## Frozen evaluation

test_metrics.csv uses class 1 for help. On 3,027 records, at .5 the model gave
1,194 true negatives, 416 false positives, 684 false negatives and 733 true
positives. Accuracy .637, balanced accuracy .629, macro-F1 .628, precision .638,
recall .517, ROC-AUC .661, average precision .625, trapezoidal PR-AUC .626 and
Brier .2282. Prior accuracy .532, average precision .468 and Brier .2490.
Compare average precision against the constant prior, since joining the two
endpoints of its precision-recall curve by a straight line inflates trapezoidal
area. Test calibration error was .0121. See both calibration tables.

The policy would issue 1,581 estimates (52.2%) assuming no direct answer. These
have balanced accuracy .613, precision .670 and recall .343 on that subset.
This misses many people who report help. Never withhold assistance based on a
negative estimate. The research preview should prompt a conversation only.

Among 575 no-phone test respondents, raw model balanced accuracy was .540 and
ROC-AUC .602. Sensitivity .950 concealed specificity of only 26/198. All such
estimates are withheld. subgroups.csv reports raw metrics and issue rates for
groups of at least 30. The lowest and highest income quintiles had 685 and
477 observations and issue rates .441 and .616. In the highest quintile the
mean estimate .438 exceeded observed .340. Overall calibration can obscure
large group errors. The 40 reportable economies are a subset of the cohort.
These unweighted comparisons do not demonstrate fairness or geographic transfer.

## Explanation

assistance.json exports one-hot coefficients, development expected effects
and the baseline log odds. Subtract the expected effect of each survey field
from its selected code coefficient. LinearExplainer validates the sum over
each field's one-hot columns. The base plus signed effects recovers log odds,
then the logistic function yields the displayed probability. All portable
test outputs matched scikit-learn and grouped SHAP. Maximum additivity error
was below 7e−16. Internet, main phone type and wage method led on the full
development background and five 500-row backgrounds (seeds 42–46).
stability.csv, assistance_importance.csv, assistance.png and local_help.png
document this check. Associations can reflect routing, correlated predictors
and opportunity. These are not causal effects.
