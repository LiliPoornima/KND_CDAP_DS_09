# Experiment 04 · Scores, profiles and gaps

Run after Batch 1 from the repository root using pandas, NumPy, SciPy, scikit-learn,
threadpoolctl, matplotlib and pytest. Versions are recorded in audit.json and
batch02/model.json. These commands regenerate the Batch 02 artifacts.

```powershell
$env:OMP_NUM_THREADS='1'
python -m scripts.financial_inclusion.experiment_04.compare
python -m scripts.financial_inclusion.experiment_04.sensitivity
python -m scripts.financial_inclusion.experiment_04.freeze
python -m pytest tests/financial_inclusion/experiment_04 -k 'not test_export' -q -p no:cacheprovider
```

Eight checks passed. The excluded Batch 1 export test reads the reserved file.
Only development rows informed fitting, references, diagnostics and selection.
The alternative composite joins anydigpayment by development ID from the raw file.
Review results before reusing the four profile names on changed data.

## Form review

The 17 fields, labels, code maps, routing and roles in questions.json match
contract.py. The codebook defines answers. The ordinal distances and equal weights
are research choices. The 15 indicators below exclude con1 (ownership gate)
and fin24 (source routing). Each dimension averages its available applicable items
only when every required response is known.

| Dimension | Items and transformation | Development mean / 100 |
|---|---|---:|
| Connectivity | Internet use, smartphone, frequency daily to never at 1, .75, .5, .25, 0 | 79.10 |
| Access | Account and debit card, equally weighted | 51.66 |
| Usage | Digital merchant payment plus account use for utilities, wages, transfers and remittances divided by applicable count (1–5) | 39.20 |
| Safety | Phone lock and independent PIN change. No lock implies zero for both | 56.74 |
| Resilience | Saved, emergency ease (.25, .5, 1 or 0 if impossible), buffer (0, 1/3, 2/3, 1) | 53.13 |

No activity excludes its payment item except the mandatory merchant baseline.
A hidden child with a contradictory answer blocks the affected score.
No phone leaves connectivity and safety unavailable. A contradictory lock answer
cannot imply zero. Use profiles.assess(answers, model, nonresponse) with the parsed
model.json and integer codes. Optional metadata distinguishes unknown and refused
for null or combined survey responses. Partial results omit the profile.
An independent formula implementation reproduced every development score.

## Selection

See outputs/financial_inclusion/experiment_04/batch02. quality.csv evaluates k=2–6.
Silhouette uses the same economy-stratified 3,000 development rows for each fit.
DB and CH describe each fitting set. Compare Ward to KMeans8k on the same
8,000 rows. Ward keeps its training partition and approximates other rows by
nearest centroid. GMM uses three starts and diagonal regularization .001.
All converged but hard partitions had silhouette at most .256. Posterior certainty
on these highly discrete scores is difficult to interpret.

K-Means with four centers (seed 42, 30 starts) had silhouette .3541, DB 1.1372
and CH 28,903 versus .3244, 1.2266 and 26,692 at five. Three had slightly better
DB and CH but merged respondents with low protection across markedly different
access levels. Two largely split on safety. Four preserves both contrasts.
Five separates connected users with accounts but moderate usage from those
with no access, at reduced separation. Six further fragments lower protection
and has the lowest full K-Means silhouette. No separate resilience profile emerged.

trials.csv and stability.csv summarize 20 single-start seeds and 20 stratified
80% subsamples per k and main algorithm on the shared evaluation rows.
Ward seed trials permute input to probe ties. Drift is mean Euclidean center
movement after minimum-cost matching. Single starts are fragile (four-cluster
mean seed ARI .886). multistart.csv repeats the two finalists with 30 starts
and compares assignments over all development rows. Four achieved mean seed
and subsample ARI .9994 and .9971, five .9984 and .9970. Stability alone
does not separate the finalists.

Access and usage correlate at Spearman .599. Connectivity reaches its ceiling
for 60.8% and usage its floor for 43.0%. The three-level safety dimension
has the largest SD (.470). Interpret separation in light of this concentration.
sensitivity.csv uses maximum-overlap label alignment. Changing frequency and
emergency spacing changed 0.34% of four-profile labels. Account alone changed
12.40%, composite usage 14.07%, averaging merchant payment with the baseline
usage score 15.76%, and standardization 18.32%. Keep the original common
scale and equal opportunity weights for transparency. Membership depends
materially on these choices.

## Interpretation and files

model.json stores lexicographically sorted centers, original labels, form digest,
dimension order and unweighted references. Use nearest center, breaking ties
by first sorted ID. profiles.csv reports means, SD, counts, shares and a
survey-weight sensitivity within the cohort. profile_gaps.csv and local
development_gaps.csv use max(0, development mean minus observed score) on
0–1 scales. The officer result multiplies by 100 and ranks up to two positive
differences with ties resolved in dimension order. A profile average can hide
an individual shortfall. These comparisons describe the selected 75-economy
cohort and cannot establish lending suitability or generalization to new economies.

- P00 has the largest shortfalls in safety (53.3 points) and access (40.2).
- P01 has access above average but a 49.3-point safety gap. Check the lock
  and independent change answers before offering help.
- P02 has high connectivity and protection with gaps in access (36.6) and
  usage (30.6). Review account and card channels and applicable payment methods.
- P03 averages above reference across all dimensions. Check individual gaps.

Local data/financial_inclusion/experiment_04 contains matrix.csv (five columns),
scores.csv, indicators.csv, reasons.csv, samples.csv, development_labels.csv
and development_gaps.csv. Join ID-bearing tables on wpid_random. The matrix
uses development file order. The test holdout remains reserved for later evaluation.
