# Explainable digital financial inclusion gap profiling using global household data

## Frozen primary method · Experiment 05 Pathway 01

Use the 17-field contract (04.1), original five dimension mappings, four-center release 04.2 and its original 50,000-person development means. Keep the original IDs, names and descriptions. Apply the Experiment 05 direct explanation (05.1), individual and profile-level positive gaps, response-based support rules and partial scoring. Only complete cases receive a profile. This selection preserves the evaluated reference population and the explanation background.

The [adult sensitivity analysis](ADULT_ONLY_SENSITIVITY_ANALYSIS.md) is separate evidence. No adult-fitted center or recalculated reference enters the primary pipeline. Restricting the sample moved reference scores by at most 1.19 points. Refitting shifted the P02/P03 boundary without demonstrating better applicant support. The Experiment 04 classifier remains a comparative fidelity measure. The assistance cohort, predictor selection and abstention procedures below describe exploratory Pathway 02 only. Neither supervised model contributes to primary profile assignment or recommendations.

## Population and measurement

Use the supplied Global Findex 2025 release (2024 observations) as a cross-sectional respondent sample. Keep two analysis populations. For profiling, require personal phone use/ownership as operationalized by con1 and all five scores. Allocate development places proportionally by economy with largest remainders, ordering respondents within economy by seeded identifier digest. The remainder provides within-economy test cases. For assistance, require account_fin=0, an observed binary fin11_2 response and sufficient predictors. Preserve every shared split. Split new IDs in sorted order with seed 42, stratifying on response and phone status at the prior test fraction 8525/58525.

[The feature dictionary](FINAL_FEATURE_SELECTION.csv) maps PDF pages, valid codes, availability, survey routes and actual form wording. The 17 profile fields include two routing variables. The form adds an ownership gate and an optional reported response. The PDF's internet item maps to internet_use. Survey aggregates are approximated by direct questions. In particular, account_fin includes debit cards and some account ownership inferred from transactions. A direct self-report may differ. Mobile money alone can produce account=1 while account_fin=0.

## Proposed scores and gaps

These are research conventions. The codebook defines response categories and derived survey variables. It does not prescribe the following scores. Use equal arithmetic means of applicable mapped indicators, higher indicating greater participation, protection or resources.

|Dimension|Inputs and weights within dimension|
|---|---|
|Digital Connectivity|Mean of recent internet, smartphone and frequency (daily to never mapped to 1, .75, .5, .25, 0). con1 gates access to the phone items.|
|Financial Access|Half each for account and card. A functional card-free account receives partial credit.|
|Digital Financial Usage|Merchant payment plus applicable utility, wage, transfer and domestic remittance channels. Digital/account channel 1, other active channels 0. Exclude no activity from the mean.|
|Digital Safety|Half each for securing the phone and independently changing the credential. No lock implies zero for the skipped change question.|
|Financial Resilience|Mean of saving, emergency-funds difficulty (.25, .5, 1) and duration of expense coverage (0, ⅓, ⅔, 1). fin24 routes difficulty. Inability to raise funds implies zero for that item.|

Shown missing, invalid, unknown or refused indicators prevent a complete dimension. Structural zeros require the specified parent answer. Display available scores for partial records and withhold full assignment and its explanation. On fractions, compute max(0, development mean − score) separately for each available dimension. Substitute the centroid for the score for profile summaries. Rank positive differences before rounding, breaking ties in table order, taking at most two. Multiply by 100 for display points. Recommendations follow observed answers and gaps. The reference is descriptive and implies no service entitlement or lending threshold.

## Selection and exclusion logic

Prefer actionable, coded, officer-askable items with identifiable routes. Use one representation of each behavior where practical. The following documents the scope rationale, including trade-offs, without asserting every exclusion was experimentally tested.

|Excluded or restricted fields|Reason|
|---|---|
|ID, year, economy, region, population, survey weight|Sampling, linkage and descriptive context only. Geographic shortcuts impair transportability.|
|Age, gender, education, income quintile, employment, residence|Metadata for subgroup review. Avoid direct demographic predictors.|
|account_fin, account_mob, dig_account|FI status gates assistance and is constant there. Separate ownership aggregates overlap account. Mobile-only access remains informative through account.|
|anydigpayment, underlying transaction details|Avoid stacking derived and component measures. Use the aggregate as a sensitivity check.|
|borrowed, detailed credit and product questions|Borrowing can reflect opportunity or distress. Product-specific routes narrow scope.|
|con21–23 and other experience or fraud items|Exposure and incidents have ambiguous direction as measures of capability.|
|fin11_2, profile ID, scores and generated gaps|Keep the observed outcome separate from all predictors and avoid conditioning assistance on profile completeness.|
|fin2, con12, con18, con19, fin24 and fin24a in assistance|Card overlaps the ownership gate. Phone follow-ups and emergency funding routes introduce conditional availability. Retain handset with an explicit structural skip and fin24b for coverage duration.|

Other raw fields fall outside the specified constructs or repeat routed detail. No exhaustive variable search or causal screening is implied.

## Partition and explanations

Compare unstandardized Euclidean K-Means, Ward and diagonal Gaussian mixtures at k=2…6. Use the shared 3,000-row silhouette sample and fitted-row Davies–Bouldin (lower) and Calinski–Harabasz (higher). Ward uses 8,000 rows and nearest-centroid extension. Compare against matched K-Means as well as the full fit. Review membership sizes, adjusted Rand agreement across seeds and 80% subsamples, sensitivity and practical distinctions. Separate single-start stress tests from 30-start K-Means at k=4 and 5.

For scores x choose the two smallest squared distances, preserving center order on ties. Hold winning center a and runner-up b fixed throughout explanation. The margin is ||x−b||² − ||x−a||². With w=2(a−b) and development mean μ, the base is ||b||² − ||a||² + w·μ. Each interventional SHAP value is wⱼ(xⱼ−μⱼ). Positive terms favor a. This linear contrast makes a single mean background equivalent to averaging over the development distribution for this calculation. Recomputing the winning pair under masking would define another function. Flag margins at or below the development fifth percentile. The margin has squared-distance units and no probability interpretation.

## Supervised procedures

Use shuffled stratified five-fold development validation (seed 42). Experiment 04 predicts frozen cluster labels from the same five scores. Favor logistic regression within .001 of the best mean macro-F1. The clustering teacher is shared across folds. Experiment 05 predicts a survey response. Code 1 (could use independently) as 0 and 2 (need help opening) as 1. Omit codes 3/4 and blanks from labelled analysis. Opening and use are different tasks.

Short inputs are con1, internet_use and account. Rich adds merchant payment, utilities, wages, transfers, remittances, saving, fin24b and handset type. Require known phone and internet plus at least half the other applicable inputs for both sets in cohort construction. Keep nominal categories, including inactivity. Encode unavailable as −1 and structurally skipped handset as −2. Fit one-hot categories within training folds, ignoring unseen categories in validation. Preview checks the rich set and supported codes. Avoid direct leakage by excluding target, profile labels and metadata. Shared survey routes and proxy information remain possible.

Compare pooled out-of-fold Brier scores, preferring logistic within .003. Use native probabilities without post-hoc calibration. Check AUC ≥.60 and Brier improvement >.005 over prior. Evaluate increasing half-widths 0 to .25 by .05 around .5, requiring ≥30% coverage and ≥.65 balanced accuracy. Separately restrict phone groups using development balanced accuracy ≥.55. Apply both filters at inference. Eligible reported codes 1/2 override estimates, refusal suppresses inference. Unknown or absent reports may allow an estimate. Unsupported, insufficient or uncertain cases should be asked directly when appropriate.

Report unweighted model metrics. Show survey-weighted descriptive shares separately. Use ten equal-width probability bins for absolute calibration error weighted by bin count. Use average precision alongside trapezoidal PR area. Subgroup Wilson 95% intervals describe simple proportions without design adjustment. Suppress performance below 30 evaluated rows. No threshold was changed in this audit.
