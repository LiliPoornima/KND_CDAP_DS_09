# Experiment 04 and 05 · Research comparison

| Question | Experiment 04 | Experiment 05 |
|---|---|---|
| What assigns the profile? | Frozen four-centroid K-Means | Same centroids and ordering |
| What does SHAP explain? | Multinomial surrogate class logit | Fixed nearest-alternative squared distance difference |
| What can disagree? | Surrogate differed in 3 of 8,525 previous test rows | Direct assignment has no classifier approximation |
| Fidelity evidence | 99.9648% surrogate agreement on the previous evaluation | All 50,000 development labels and gaps preserved, exact explainer error ≤3.34e−16 |
| Local evidence runtime | 0.0509 ms | 0.0344 ms |
| Incomplete dimensions | No profile, available evidence retained | Same behavior plus independent assistance assessment |
| Officer interpretation | Which inputs raise a classifier output? | Which dimensions distinguish this profile from its nearest alternative? |

Experiment 04 already assigned profiles directly. The improvement is the
explanation target. A different runner-up changes the direction being explained.
The margin is conditional on the observed pair and does not measure credit risk.
The comparison script timed the median of five passes over the same 2,000
development score vectors, seed 42, excluding input scoring, network and UI.
One sampled surrogate prediction disagreed with its direct assignment. Timing
is machine-specific. Earlier holdout results come from the saved Batch 03
report. They were not retuned. The Experiment 05 model never uses that surrogate.

## What the second pathway adds

The independent target concerns reported capability among respondents without
a financial institution account. Of 21,017 valid labels, 21,009 met predictor
requirements. The rich logistic model used 17,982 development rows and the
frozen test comprised 3,027. On the latter, balanced accuracy improved from
.500 to .629 and Brier from .249 to .228. The richer set improved pooled
development ROC-AUC from .635 to .660. Internet use, phone type and wage
method were the largest global contributions. See BATCH02 and BATCH03 for
feature evidence, calibration, subgroup findings and thresholds.

These figures answer a different question from profile fidelity. A classifier
can easily reproduce nearest-centroid boundaries yet have modest discrimination
on observed survey responses. Predicted assistance is a low-confidence research
aid. Low recall among issued estimates, poorer no-phone discrimination and
subgroup calibration differences support asking directly. A phone-free
applicant can request guided onboarding. Account holders can still receive
profile-based support. The system never requires a profile to honor a direct
request, makes no automated lending decision and offers no evidence of
intervention effectiveness. Validate wording, calibration and usefulness with
local applicants before considering operational deployment.
