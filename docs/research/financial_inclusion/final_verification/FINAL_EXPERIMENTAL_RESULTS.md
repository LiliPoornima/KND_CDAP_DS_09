# Verified experimental results

See [numeric tables](PAPER_READY_TABLES.md) and [source register](PAPER_EVIDENCE_INDEX.md). Results use unweighted respondents unless labelled weighted.

## Cohort reconstruction

The original 144,090 × 199 file covers 140 economies. There were 144,090 distinct nonmissing IDs, no duplicate rows and 18,562,961 empty cells. The latter include survey skips. For con12, 14,862 skips followed a no-phone answer, 102 had unresolved parent answers and 64,463 were missing despite phone eligibility. Of 129,126 personal phone respondents, 64,232 passed connectivity requirements. All five dimensions retained 58,525 (40.62%) from 75 economies. The profile split contains 50,000 development and 8,525 test respondents. No respondent without a personal phone qualifies.

Among 48,118 without FI accounts, 25,845 had blank fin11_2, 1,060 unknown and 196 refused. The 21,017 labelled responses comprised 11,076 independent-use and 9,941 help-opening responses. All had account_fin=0, including 1,361 with broader account access. Predictor requirements removed eight. The final 21,009 (14.58% of raw) span 58 economies and include 3,947 without phones. Development counts were 9,463 and 8,519, test counts 1,610 and 1,417 respectively. Weighted descriptive help prevalence was 47.72%. Shared respondents stayed in development (10,754) or test (1,794), with zero crossovers. New respondents contributed 7,228 and 1,233 respectively.

## Dimensions and clustering

Development means in display points were 79.10 connectivity, 51.66 access, 39.20 usage, 56.74 safety and 53.13 resilience. Connectivity reached its ceiling in 60.78% of cases. Usage had 42.96% at zero. Access and safety each had only three values. Access–usage Spearman correlation was .599 and connectivity–safety .499. The indicators are interpretable prompts but coarse, overlapping measurements.

|k|Full K-Means silhouette|Interpretation of centers|
|---|---:|---|
|2|.35382|Mainly separates phone protection. Financial differences remain inside groups.|
|3|.34502|Best DB (1.125) and CH (29,523), but combines different levels of financial participation among those with low protection.|
|4|.35408|Separates financial participation from device protection, with each group ≥20.63%.|
|5|.32435|More detail on usage among protected respondents. Lower separation and little stability advantage.|
|6|.31233|Further splits among low-protection respondents. DB worsens to 1.299 and CH falls to 24,591.|

The .00026 silhouette difference between two and four offers little evidence on its own. At four, DB was 1.137 and CH 28,903. Archived Ward and mixture silhouettes at four were .327 and .256. Mixture BIC favors six within that family. Ward's smaller fit makes raw CH comparisons inappropriate. Four is a defensible interpretive compromise. It is not a uniquely established population structure.

Across 20 trials per condition, mean four-center ARI was .886 for single-start seed changes and .787 for subsampling. With 30 starts it was .99937 and .99709 versus .99841 and .99701 for five. Archived alternative scoring changed .34% of assignments for ordinal recoding, 12.40% for account alone, 14.07% for aggregate usage, 15.76% for the merchant variant and 18.32% for standardization. The merchant variant averages existing usage with merchant payment, which already contributes to usage.

|ID|Development n (%)|Test n|Centroid interpretation and largest positive gaps in points|
|---|---:|---:|---|
|C02-P00|11,207 (22.414)|1,848|Multiple inclusion barriers. Safety 53.26, access 40.22.|
|C02-P01|10,317 (20.634)|1,739|Financially active with limited phone protection. Safety 49.33, connectivity 10.51.|
|C02-P02|10,699 (21.398)|1,793|Connected with limited financial access and use. Access 36.55, usage 30.60.|
|C02-P03|17,777 (35.554)|3,145|Broad digital participation. No positive centroid gap. Individuals may have gaps.|

Centroids matched group means within 1e−13. Both experiments use the same scoring and centers. The replay matched saved scores on both partitions and all development assignments and individual gap rankings. The full profile table includes all five means and support suggestions.

## Generated labels and explanation fidelity

Logistic regression led development mean macro-F1 (.999449, SD .000317), ahead of forest (.999081), boosting (.998792) and neural network (.998230). Test accuracy was 99.965%, 99.894%, 99.918% and 99.953% respectively. The selected model agreed on 8,522/8,525 cases, balanced accuracy .999697 and macro-F1 .999642. Pairwise nearest-center boundaries are linear in these same inputs, making near-perfect mimicry plausible. The archived linear SHAP reconstruction error was at most 8.53×10⁻¹⁴ in raw class logits.

Direct explanation matched the independent exact explainer across 259 cases spanning all ten observed ordered pairs. Maximum feature discrepancy was 3.33×10⁻¹⁶, maximum baseline discrepancy 3.89×10⁻¹⁶ and maximum additivity residual across 50,000 cases 7.22×10⁻¹⁶. There were no exact ties and 2,500 margins at or below .06185451. Safety contributed most in mean absolute margin units (.320), followed by usage (.235), access (.216), connectivity (.094) and resilience (.043). These summarize varying pairs. They cannot establish causal leverage.

## Assistance prediction with observed answers hidden

Development pooled rich logistic AUC was .6604 and Brier .2292 versus .6347 and .2320 for short logistic. [The comparison](FINAL_MODEL_COMPARISON.csv) separates pooled predictions, fold means and sample SD. Only the selected assistance estimator and a constant development prior have audit test comparisons. No other assistance candidate was run on test.

|Test evaluation|n|Accuracy|Balanced|Macro-F1|Precision|Recall|AUC|AP|Brier|ECE|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Prior|3,027|.532|.500|.347|0|0|.500|.468|.2490|.0056|
|All estimates|3,027|.637|.629|.628|.638|.517|.661|.625|.2282|.0121|
|Issued only|1,581|.663|.613|.605|.670|.343|.641|.557|.2223|.0147|

The prior never predicts help, so precision uses zero by convention. Trapezoidal PR area is .6265 overall and .5609 issued. For a constant score, linear interpolation to the endpoint gives a misleading .7341. Use AP .4681 for baseline comparison. Overall mean probability .4724 was close to observed .4681. Low aggregate calibration error can coexist with subgroup mismatch and sparse high bins. Internet use and handset type led absolute grouped log-odds contributions (.318 and .150). The illustrated issued estimate is .6503.

**The combined policy fails the development quality criterion used for band selection.** The .10 half-width alone retained 12,262/17,982 (68.19%) with balanced accuracy .6569. Development phone-group balanced accuracy was .5912 for owners and .5291 without phones. Adding the separate restriction left 9,653 (53.68%) with balanced accuracy .6067 and recall .3371. The original gate tested the band in isolation.

Test coverage was 52.23% (95% Wilson 50.45–54.00%). Of 1,446 abstentions (47.77%), 445 were phone restriction alone, 871 uncertainty alone and 130 both. Accuracy intervals were 61.93–65.36% overall and 63.92–68.58% issued. Confusion counts (TN, FP, FN, TP) changed from (1194, 416, 684, 733) to (827, 109, 424, 221). Of 1,417 help responses only 221 (15.60%) received a positive estimate, 424 a negative estimate and 772 no estimate. This is distinct from recall conditional on issuance. In actual preview an explicit answer overrides the estimate.

## Selection and subgroup results

Profile retention for gender codes 1 and 2 was 30,562/75,580 and 27,963/68,510. Test agreement was 4,430/4,430 and 4,092/4,095. Assistance issuance differed at 941/1,879 and 640/1,148. Income quintiles 1 and 5 had coverage 302/685 (44.1%) and 294/477 (61.6%). For the 477 cases in quintile 5, the mean estimated probability was .438 versus .340 observed. Only one issued test probability fell in the (.8, .9] bin. Without phones, unfiltered accuracy was 66.78% in 575 tests, yet balanced accuracy was .5405 and AUC .6019. None received estimates. Reported preferences remain available.

[Subgroup data](../../../../outputs/financial_inclusion/final_verification/subgroups.csv) cover both tasks, including age, education, gender, income, employment, residence, region, economy and phone. Retention uses original group size. Coverage uses eligible test size. Profile coverage of one is conditional on complete cases. Missing rates with zero denominators are undefined. Confidence intervals do not account for survey design, multiple comparisons or model selection.
