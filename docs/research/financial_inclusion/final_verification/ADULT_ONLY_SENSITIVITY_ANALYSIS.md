# Adult-only sensitivity of financial inclusion profiling

**Recommendation — investigate a separately validated adult model before adopting an applicant-specific partition.** Retain the frozen Experiment 05 model as the reproducible benchmark for the current paper. The four broad patterns remain recognizable. Refitting on adults materially changes the boundary between broad participation and connected respondents with low usage. The evidence supports continued use of individual score gaps as conversation prompts. It does not establish which clustering better serves applicants.

[Comparison figures, three-page PDF](../../../../outputs/financial_inclusion/final_verification/adults/adult_comparisons.pdf) · [Original verification](FINAL_RESEARCH_VERIFICATION.md) · [Scoring conventions](FINAL_METHODOLOGY.md)

## Population and separation

The source age field was joined by unique respondent ID to the original manifest and checked against both saved splits. Missing values and invalid ages were zero throughout. The operational check required integer ages 15–120, with 15 the survey lower bound and 120 a plausibility screen. Observed ages were 15–100. Adult means age ≥18 for this analysis. The raw file included 5,481 under 18 and 138,609 adults across 140 economies.

|Eligible sample|Total|15–17|18+|Adult %|Economies retained|Median age (all ages)|
|---|---:|---:|---:|---:|---:|---:|
|Development|50,000|2,103|47,897|95.79|75/75|34|
|Test|8,525|394|8,131|95.38|75/75|34|
|Combined|58,525|2,497|56,028|95.73|75/75|34|

|Age|Development|Test|
|---|---:|---:|
|15–17|2,103|394|
|18–24|9,386|1,658|
|25–34|13,519|2,293|
|35–44|10,491|1,756|
|45–54|6,706|1,151|
|55–64|4,640|724|
|65+|3,155|549|

The test split contributed age and economy counts only. No respondent changed partitions. All remaining results use unweighted development records. [Audit](../../../../outputs/financial_inclusion/final_verification/adults/age_audit.csv) · [Age bands](../../../../outputs/financial_inclusion/final_verification/adults/age_bands.csv) · [Individual years](../../../../outputs/financial_inclusion/final_verification/adults/age_years.csv)

## Stage A · Restrict respondents and hold the model fixed

The original 17-field scorer reproduced saved development scores. Nearest-center assignments from the Experiment 05 frozen release reproduced all 50,000 labels. Restricting those predictions to adults is equivalent to applying the same centers to the adult subset. The model's reference remains fixed. The adult means below provide a second, hypothetical reference.

|Dimension, points out of 100|Original|Adult|Change|
|---|---:|---:|---:|
|Digital Connectivity|79.10|78.95|−0.15|
|Financial Access|51.66|52.85|+1.19|
|Digital Financial Usage|39.20|39.89|+0.70|
|Digital Safety|56.74|56.10|−0.64|
|Financial Resilience|53.13|53.30|+0.17|

|Profile|Original n (%)|Adult frozen n (%)|Adult refit n (%)|
|---|---:|---:|---:|
|C02-P00 · Multiple inclusion barriers|11,207 (22.41)|10,783 (22.51)|10,873 (22.70)|
|C02-P01 · Financially active with limited phone protection|10,317 (20.63)|10,137 (21.16)|10,069 (21.02)|
|C02-P02 · Connected with limited financial access and use|10,699 (21.40)|9,629 (20.10)|12,224 (25.52)|
|C02-P03 · Broad digital participation|17,777 (35.55)|17,348 (36.22)|14,731 (30.76)|

With centers fixed, the largest absolute within-profile mean change was 0.74 points. P02 lost 1,070 younger respondents and its share fell by 1.29 percentage points. The first two positive profile gaps retained their order throughout Stage A, including when recalculated against adult means.

Individual shortfalls equal max(0, reference − score). Changing centers alone cannot change an individual's gaps. Switching to adult means changed the leading gap for 134 adults (0.28%) and the ordered list of up to two gaps for 326 (0.68%), including changes in availability of a positive shortfall. Ties use the original dimension order. These counts concern rankings, not changes in the magnitude of each gap.

[Reference scores](../../../../outputs/financial_inclusion/final_verification/adults/references.csv) · [Profile shares and priorities](../../../../outputs/financial_inclusion/final_verification/adults/profiles.csv) · [Composition figure](../../../../outputs/financial_inclusion/final_verification/adults/composition.png)

## Stage B · Fit separate adult candidates

Use the unchanged five scores on 0–1 scales and Euclidean K-Means with seed 42 and 30 initializations, matching the original comparison. No standardization, survey weighting, new predictor or age feature was introduced. Silhouette uses one economy-stratified sample of 3,000 adults (seed 43). Davies–Bouldin and Calinski–Harabasz use all 47,897 adults. Each stability cell reports mean adjusted Rand index against its corresponding adult candidate on the same 3,000 rows over seeds 0–19. Subsampling uses economy-stratified 80% draws (38,317 adults) and varies initialization. The evaluation rows may overlap training, so this is partition stability.

|k|Silhouette ↑|DB ↓|CH ↑|Smallest %|30 starts seed / subsample|Single start seed / subsample|
|---|---:|---:|---:|---:|---:|---:|
|2|.3535|1.245|28,198|44.33|1.0000 / .9999|.7542 / .7275|
|3|.3399|1.144|27,950|27.67|.9994 / .9973|.7494 / .7837|
|4|.3497|1.133|27,467|21.02|.9999 / .9981|.8256 / .8962|
|5|.3254|1.228|25,299|14.12|.9991 / .9982|.7629 / .8063|
|6|.3088|1.303|23,364|11.14|.9932 / .9865|.6899 / .7762|

Two clusters lead on silhouette and CH and largely separate safety practices (6.1 versus 95.9 points). Three leave low-protection respondents together. Four provide the lowest DB and distinguish financially active respondents with limited phone protection from those with multiple barriers. Five expose a protected group with access around 71 but usage around 26. Six further divide low-protection groups. Four remains interpretable without being a unique statistical optimum.

The [original comparison](../../../../outputs/financial_inclusion/final_verification/clustering.csv) reported four-cluster silhouette .3541, DB 1.137 and CH 28,903 on a different cohort. The [original 30-start ARIs](../../../../outputs/financial_inclusion/final_verification/stability.csv) were .9994 and .9971 on all development rows. The adult estimates use a common evaluation subset for every k. Differences between these stability estimates should not be interpreted as improvement.

[Candidate counts and centers](../../../../outputs/financial_inclusion/final_verification/adults/candidates.csv) · [Quality](../../../../outputs/financial_inclusion/final_verification/adults/quality.csv) · [400 trials](../../../../outputs/financial_inclusion/final_verification/adults/trials.csv) · [Stability, SD and range](../../../../outputs/financial_inclusion/final_verification/adults/stability.csv) · [Figure](../../../../outputs/financial_inclusion/final_verification/adults/quality.png)

## Matched four-profile comparison

Hungarian matching maximized the assignment overlap on shared adult rows. Original P00–P03 correspond to adult labels 1, 0, 2, 3 respectively. Adjusted Rand index was **.84285** and aligned agreement **45,017/47,897 (93.99%)**. Of 2,880 changes, 2,525 (87.67%) moved from P03 to P02. P02 gained 5.42 percentage points and P03 lost 5.46 compared with the same adults under frozen assignment.

|Frozen → refit|P00|P01|P02|P03|
|---|---:|---:|---:|---:|
|P00|10,744|0|39|0|
|P01|81|9,969|79|8|
|P02|48|0|9,581|0|
|P03|0|100|2,525|14,723|

|Aligned centroid change, points|Connectivity|Access|Usage|Safety|Resilience|
|---|---:|---:|---:|---:|---:|
|P00|+.27|+.27|+.04|+.01|+.29|
|P01|+.04|+.79|+.44|+.09|−.18|
|P02|−.19|+13.87|+3.14|+.74|+1.17|
|P03|+.86|+1.79|+8.92|−.28|+1.73|

Profile gaps below use observed assigned-group means and the same adult reference on both sides. Centers and final assigned-group means can differ slightly at convergence.

|Profile|Frozen adult gaps → refit gaps (points)|Support interpretation|
|---|---|---|
|P00|Safety 52.63, access 41.23 → safety 52.61, access 41.14|Offer both access guidance and private device-protection support.|
|P01|Safety 48.72, connectivity 10.30 → safety 48.61, connectivity 10.33|Retain the focus on securing devices while maintaining usable channels.|
|P02|Access 37.01, usage 31.00 → usage 28.17, access 23.88|Check actual account access first. Where access exists, explore barriers to using relevant channels.|
|P03|No positive group gap → none|Review individual gaps before offering support.|

The 2,525 movers averaged **77.49 access, 22.12 usage and 100 safety**. Their pattern explains why describing every P02 respondent as lacking access would be misleading. On identical adult evaluation rows, frozen silhouette was .3527 versus .3497 after refitting. Adult within-cluster squared error fell from 12,222.98 to 12,199.46 (0.19%). This small in-sample objective change coexists with material redistribution. High within-sample seed stability cannot establish invariance to changing the cohort.

[Means, SD, quartiles, centers and gaps](../../../../outputs/financial_inclusion/final_verification/adults/dimensions.csv) · [Transitions](../../../../outputs/financial_inclusion/final_verification/adults/transition.csv) · [Agreement](../../../../outputs/financial_inclusion/final_verification/adults/agreement.json) · [Individual rankings and movers](../../../../outputs/financial_inclusion/final_verification/adults/diagnostics.json) · [Figure](../../../../outputs/financial_inclusion/final_verification/adults/movement.png)

## Research interpretation and limits

The age restriction alone had little effect on aggregate scores or the practical ordering of individual shortfalls. Re-estimation preserved the four broad themes but redistributed a substantial group with access and low usage. This warrants option 2 for future adult-specific use. Keep the published benchmark frozen and present both stages together. Before replacing it, validate the P02/P03 distinction and usefulness of suggested support in an independent adult applicant sample. Treat assistance prediction as a separate exploratory study outside the primary methodology.

This sensitivity comparison cannot isolate age from changes in the empirical score distribution or optimization path. No significance threshold was prespecified. All 75 economies remain, but composition may change within economies. The sample still requires phone eligibility and complete scores. Survey adults are not a validated applicant population. Neither clustering quality nor stability establishes lending utility, fairness or causality.

## Reproduction

Run from the project root in the existing environment (scikit-learn 1.7.2). [Analysis script](../../../../scripts/financial_inclusion/final_verification/adults.py) · [Diagnostics and figures](../../../../scripts/financial_inclusion/final_verification/adult_figures.py). Only the dedicated adults output folder is regenerated. No fitted estimator is exported.

```powershell
$env:OMP_NUM_THREADS = "1"
python -X utf8 -m scripts.financial_inclusion.final_verification.adults
python -X utf8 -m scripts.financial_inclusion.final_verification.adult_figures
```
