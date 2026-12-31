# Fairness-Stable and Explainable Behavioural-Data Credit Scoring for Thin-File Borrowers

**Authors:** [Author name], [Department], [Organization], [City, Country], [email or ORCID]

---

***Abstract*—Borrowers without a credit bureau record, known as thin-file borrowers, are often scored with little information or excluded from formal credit. Behavioural data such as repayment, tax and bank-account records is often proposed as a remedy, but studies usually report accuracy for all applicants together and add every new data source at once. This paper tests five types of behavioural data one at a time on the Home Credit – Credit Risk Model Stability dataset, using 954,421 loan applications split by time. The five types are credit bureau records, previous applications, instalment payments, tax-registry records and bank accounts. For each type, it measures four properties separately for thin-file borrowers: discrimination, probability calibration, group fairness, and the stability of SHAP explanations when the model is retrained. Four models are compared with paired bootstrap confidence intervals. With LightGBM, adding all behavioural data raised the area under the ROC curve by 0.096 for borrowers with a bureau record but by only 0.015 for thin-file borrowers, an interval that includes zero. Only previous applications helped thin-file borrowers measurably (+0.012). The main reason is that 70 percent of thin-file applicants had no record of any of the other four types. Behavioural data also changed how thin-file borrowers were treated: thin-file borrowers who repaid went from being flagged 12 percentage points less often than others to 8 points more often, because the absence of a record became a risk signal. Calibration was good within groups, but every model overestimated risk after the default rate fell over time. SHAP explanations were stable across refits. A decision-support prototype for bank officers shows each reason's stability.**

***Keywords*—credit scoring, thin-file borrowers, financial inclusion, behavioural data, fairness, calibration, explainable machine learning, SHAP, dataset shift**

---

## I. Introduction

About 1.4 billion adults worldwide have no account at a financial institution, and many more have no formal credit record [1]. When a lender checks a credit bureau for such an applicant, it finds nothing. These applicants are called *thin-file* borrowers. Without a record, a lender may reject them, price their loans higher, or rely on a few application details. All of these can keep creditworthy people out of formal credit.

One proposed answer is to use other data about the borrower's behaviour: mobile phone use [2], [3], tax and income records, bank accounts, or repayment records held by the lender itself. The hope is that such data can stand in for the missing bureau record.

Most studies of such data have four gaps:

- They report accuracy for all applicants together, so it is not clear whether thin-file borrowers gain.
- They add all new data at once, so it is not clear which type of data helps.
- They rarely check, for thin-file borrowers specifically, whether the extra data keeps probabilities calibrated, treats groups fairly, and gives explanations that would survive retraining.
- They usually split the data at random, so the test does not show how the model behaves on later applicants.

These checks matter. A lender sets prices from calibrated probabilities [4], and fairness gaps can widen as models become more flexible [5]. Explanations shown to a loan officer are only useful if they do not change every time the model is retrained [6]. And a model is always used on applicants who arrive after it was trained [19].

This paper addresses these gaps with one controlled experiment. Its contributions are:

1. A data-type ablation that adds and removes five types of behavioural data one at a time and measures the effect separately for thin-file borrowers, defined as having no credit bureau record.
2. For every data type, four checks evaluated together: discrimination, calibration, fairness and explanation stability, all with paired bootstrap confidence intervals.
3. A test on a split by time, comparing four model families on the same applicants.
4. A decision-support prototype that shows each reason's stability to the officer.

The research questions are:

- RQ1: Does behavioural data improve prediction for thin-file borrowers, and is the gain different from that for other borrowers?
- RQ2: Which data type helps most?
- RQ3: Are risk estimates for thin-file borrowers calibrated?
- RQ4: Are thin-file borrowers treated fairly, and how do age and gender gaps change?
- RQ5: Are SHAP explanations stable when the model is retrained?
- RQ6: Which model gives the best balance across these checks?

## II. Related Work

**Credit scoring models.** Benchmark studies show that gradient-boosted trees and ensembles usually rank risk better than logistic regression on tabular credit data [7]. This study uses XGBoost [8] and LightGBM [9], with random forest and logistic regression as baselines.

**Alternative and behavioural data.** Mobile phone records have been shown to predict repayment for borrowers without a credit history [2], [3]. These studies show that the data has value, but they usually report results for the whole population and add the new data as one block. Removing one source at a time and studying thin-file borrowers separately is less common.

**Fairness in credit.** Machine learning can change how gains and losses are shared across groups. Fuster et al. found that more flexible models benefit some groups more than others [5]. Blattner and Nelson showed that scores are noisier for borrowers with thin records, which makes lending decisions for them less efficient [10]. This study measures error-rate gaps, as in equality of opportunity [11], between thin-file and other borrowers, and across age and gender.

**Calibration and dataset shift.** A risk estimate is calibrated if, among applicants given a probability *p*, a share *p* default. Platt scaling [12] is a standard correction, and expected calibration error (ECE) [13] and the Brier score [14] measure the result. When the population changes between training and use, a calibrated model can become miscalibrated [19].

**Explanations and their stability.** SHAP values [6] are widely used to explain credit models [15]. However, different explanation methods and models can disagree [16]. Stability under retraining is rarely checked for the borrowers who most need an explanation.

## III. Data and Methods

### A. Dataset, split and thin-file definition

The Home Credit – Credit Risk Model Stability dataset [17] has 1,526,659 consumer-loan applications from one lender, made between January 2019 and October 2020. 3.14 percent had payment difficulty. Each application has a week number. The data was split by time:

| Split | Weeks | Applications | Payment difficulty | Thin-file |
|---|---|---:|---:|---:|
| Training | 32–52 | 516,598 | 3.43% | 27,415 (5.3%) |
| Validation | 53–60 | 146,177 | 4.53% | 6,386 (4.4%) |
| Test | 61–91 | 291,646 | 2.66% | 10,526 (3.6%) |

Weeks 0–31 (572,238 applications) were left out because bureau data was collected incompletely in those weeks and payment fields begin in week 32.

An applicant is **thin-file** if they have no credit bureau record. Among the 10,526 thin-file test applicants, 316 (3.0 percent) had payment difficulty, against 2.65 percent of other test applicants.

### B. Feature sets and data types

Behavioural features are aggregated from the linked tables using only information known at the decision date. Records dated after the decision are removed. Each data type has a has-record flag. Counts and totals are zero when there is no record; other values are missing.

Two data problems were corrected:

- **Tax registry.** The dataset has three tax sources covering different periods; one appears only in the test weeks, on a different scale. Mixing them made tax data appear harmful. Only the source present across training and test (weeks 34–91) is used.
- **Bank accounts.** One account table begins in week 54, after training ends, and is not used.

The feature sets are:

- **Application only:** 16 main fields from the application form.
- **Conventional:** 68 application details, with no behavioural data.
- **Full:** 268 features, the conventional set plus 200 behavioural features.

The 200 behavioural features belong to five types:

| Data type | Features |
|---|---:|
| Credit bureau records | 58 |
| Previous applications at the lender | 50 |
| Instalment payments to the lender | 73 |
| Tax registry | 9 |
| Bank accounts (deposits and debit cards) | 10 |

Each type is tested in two ways:

- **Added:** the conventional set plus that one type.
- **Removed:** the full set minus that one type.

Together with application only, conventional and full, this gives 13 feature sets.

### C. Models and training

**Models.** LightGBM is run on all 13 feature sets. Logistic regression, random forest and XGBoost are run on the application-only, conventional and full sets.

**Training.** Model settings were chosen by validation ROC-AUC from 42 candidates across the four models. LightGBM and XGBoost add trees until validation log loss stops improving for 200 rounds. No class weights are used, because they distort probabilities. Each model's probabilities are then corrected by Platt scaling fitted on the validation applicants. Age and gender are not model inputs; they are used only in the audit. Test applicants are not used for any choice.

### D. Evaluation

**Discrimination and calibration.** Discrimination is measured by the area under the ROC curve (ROC-AUC). Calibration is measured by the Brier score and by ECE with ten equal-width bins:

ECE = Σ_b |Σ_{i∈b} p_i − Σ_{i∈b} y_i| / N, (1)

where *p_i* is the predicted probability, *y_i* the outcome, and *N* the number of applicants. Mean bias, the mean predicted probability minus the observed rate, shows whether risk is over- or underestimated.

**Fairness.** Each model has one threshold, chosen to flag 30 percent of validation applicants. Because payment difficulty is lower in the test weeks, this flags 24–27 percent of test applicants. The false-positive rate (FPR) is the share of applicants who repaid but were flagged. The thin-file gap is

Gap = FPR_thin − FPR_record, (2)

where FPR_thin is the rate for thin-file applicants and FPR_record the rate for applicants with a bureau record. A negative gap means thin-file applicants are flagged less often. Age (six bands) and gender gaps are the largest minus the smallest group rate, also measured within thin-file applicants. A group needs at least 30 applicants to be included.

**Explanation stability.** Each feature set is refitted five times, on different stratified 70 percent samples of the training data. Each refit explains the same 1,000 thin-file and 1,000 other test applicants with exact LightGBM SHAP values. For each pair of refits, three measures are computed:

- the Spearman correlation of mean absolute SHAP values;
- the Jaccard overlap of the ten most important features;
- the cosine similarity of the SHAP matrices.

**Uncertainty.** All intervals are 95 percent percentile intervals from 1,000 bootstrap resamples [20] of the test applicants, stratified by outcome and borrower type, with seed 42. The same resamples are used for every model and feature set, so differences between them are paired. No correction for multiple comparisons is applied.

## IV. Results

### A. RQ1: Does behavioural data help thin-file borrowers?

Table I gives ROC-AUC with the conventional and full sets. For every model, behavioural data helped borrowers with a bureau record by about 0.09 to 0.11. For thin-file borrowers the gain was much smaller, and only logistic regression gained clearly. With LightGBM the gain was 0.015 (95% CI −0.003 to 0.033) for thin-file borrowers and 0.096 (0.091–0.100) for others.

Application details alone ranked thin-file borrowers as well as or better than others (LightGBM, application only: 0.725 against 0.673). Behavioural data reversed this. With all features, LightGBM reached 0.855 for borrowers with a bureau record and 0.763 for thin-file borrowers. **Behavioural data widened the accuracy gap between the two groups.**

**TABLE I. ROC-AUC FOR THIN-FILE BORROWERS AND GAIN FROM BEHAVIOURAL DATA**

| Model | Thin-file, conventional | Thin-file, full | Gain, thin-file (95% CI) | Gain, with record (95% CI) |
|---|---:|---:|---:|---:|
| Logistic regression | 0.709 | 0.744 | 0.035 (0.019–0.052) | 0.114 (0.109–0.119) |
| Random forest | 0.753 | 0.755 | 0.002 (−0.016 to 0.021) | 0.089 (0.084–0.094) |
| XGBoost | 0.751 | 0.763 | 0.012 (−0.007 to 0.030) | 0.096 (0.092–0.101) |
| LightGBM | 0.747 | 0.763 | 0.015 (−0.003 to 0.033) | 0.096 (0.091–0.100) |

### B. RQ2: Which data type helps most?

Table II gives the change in ROC-AUC when each type is added to the conventional set or removed from the full set (LightGBM).

- **Previous applications** were the only type that helped thin-file borrowers: +0.012 (0.001–0.024) when added, −0.006 (−0.012 to −0.001) when removed. Both intervals only just exclude zero.
- **Credit bureau records, previous applications and instalment payments** all helped borrowers with a bureau record clearly.
- **Tax-registry and bank-account records** made no measurable difference for either group.

**TABLE II. CHANGE IN ROC-AUC BY DATA TYPE (LIGHTGBM)**

| Data type | Added, thin-file | Added, with record | Removed, thin-file | Removed, with record |
|---|---:|---:|---:|---:|
| Credit bureau records | −0.007 | +0.085ᵃ | +0.005 | −0.032ᵃ |
| Previous applications | +0.012ᵃ | +0.054ᵃ | −0.006ᵃ | −0.002ᵃ |
| Instalment payments | +0.004 | +0.054ᵃ | −0.001 | −0.004ᵃ |
| Tax registry | +0.004 | −0.001 | −0.002 | +0.002ᵃ |
| Bank accounts | −0.000 | +0.000 | +0.001 | −0.000 |

ᵃ The 95% paired bootstrap interval excludes zero.

Table III explains the small thin-file gains. Most thin-file applicants had no record of any other type, so behavioural data had little to work with.

**TABLE III. SHARE OF TEST APPLICANTS WITH EACH TYPE OF RECORD**

| Data type | Thin-file | With bureau record |
|---|---:|---:|
| Previous applications | 18.0% | 87.7% |
| Instalment payments | 4.5% | 79.9% |
| Tax registry | 13.7% | 15.9% |
| Bank accounts | 1.0% | 8.7% |
| None of these four | 70.3% | — |

### C. RQ3: Are thin-file estimates calibrated?

Calibration was good within groups (Table IV); thin-file ECE was 0.010 or less for every model. But every model overestimated risk for borrowers with a bureau record, by 1.2 to 1.4 percentage points. The models were calibrated on the validation weeks, when 4.5 percent had payment difficulty, and tested on later weeks, when 2.7 percent did. This is dataset shift [19], which a random split would hide.

Behavioural data made thin-file calibration slightly worse. With conventional features, the thin-file bias was close to zero for every model. With all features, LightGBM thin-file ECE rose by 0.009 (0.007–0.011).

**TABLE IV. CALIBRATION, FULL FEATURE SET**

| Model | ECE, thin-file | ECE, with record | Brier, thin-file | Mean bias, thin-file | Mean bias, with record |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.007 | 0.013 | 0.0282 | +0.004 | +0.013 |
| Random forest | 0.004 | 0.014 | 0.0280 | −0.004 | +0.014 |
| XGBoost | 0.006 | 0.012 | 0.0276 | +0.004 | +0.012 |
| LightGBM | 0.010 | 0.013 | 0.0278 | +0.010 | +0.013 |

### D. RQ4: Are thin-file borrowers treated fairly?

**Thin-file gap.** With conventional features, thin-file borrowers who repaid were flagged 12 to 14 percentage points less often than other borrowers who repaid (Table V). With all features, the gap moved by +13 to +19 points for logistic regression, XGBoost and LightGBM, so thin-file borrowers were flagged as often as or more often than others. Random forest moved by only +3 points.

**Which data type.** Added alone to LightGBM, credit bureau records widened the gap by +0.080 (0.074–0.085) and tax-registry records by +0.051 (0.044–0.057). Instalment payments added +0.012 and previous applications +0.005; bank accounts narrowed it by −0.005 (−0.008 to −0.002).

**Mechanism.** Once the model sees bureau data, "no bureau record" becomes informative, and it is linked with higher risk. Thin-file borrowers who repaid are then flagged because a record is missing, not because of anything they did. SHAP supports this: bureau features carried 27 percent of total importance for thin-file borrowers, who have no bureau record (Section IV-E).

**Age and gender.** Within thin-file borrowers, the LightGBM age gap in FPR rose by +0.305 (0.286–0.336) to 0.515.

**TABLE V. FALSE-POSITIVE RATES, FULL FEATURE SET**

| Model | FPR, thin-file | FPR, with record | Thin-file gap | Gap, conventional | Change (95% CI) | Age gap, thin-file | Gender gap, thin-file |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.233 | 0.232 | +0.001 | −0.133 | +0.134 (0.127–0.141) | 0.372 | 0.117 |
| Random forest | 0.135 | 0.242 | −0.108 | −0.137 | +0.030 (0.023–0.036) | 0.187 | 0.036 |
| XGBoost | 0.258 | 0.233 | +0.025 | −0.135 | +0.160 (0.152–0.168) | 0.431 | 0.149 |
| LightGBM | 0.323 | 0.247 | +0.075 | −0.116 | +0.192 (0.183–0.200) | 0.515 | 0.179 |

### E. RQ5: Are explanations stable?

Table VI gives stability across five LightGBM refits.

- **Rankings were stable:** rank correlations were 0.91 or higher for every feature set.
- **Instalment payments made thin-file rankings least stable** (0.913). Few thin-file borrowers have instalment records, and the 73 instalment features are closely related.
- **The ten most important features overlapped 0.75 to 1.00**, with no clear trend as data types were added.

With all features, application details carried 33.1 percent of total SHAP importance for thin-file borrowers, bureau records 27.1 percent, tax registry 16.5 percent, previous applications 11.5 percent and instalment payments 11.4 percent.

**TABLE VI. EXPLANATION STABILITY ACROSS FIVE REFITS (LIGHTGBM)**

| Feature set | Rank corr., thin-file | Top-10 overlap, thin-file | Rank corr., with record | Top-10 overlap, with record |
|---|---:|---:|---:|---:|
| Application only | 0.986 | 1.00 | 0.991 | 0.93 |
| Conventional | 0.973 | 0.89 | 0.981 | 0.93 |
| + bureau records | 0.961 | 0.87 | 0.982 | 0.87 |
| + previous applications | 0.960 | 0.75 | 0.980 | 0.86 |
| + instalment payments | 0.913 | 0.87 | 0.967 | 0.87 |
| + tax registry | 0.973 | 0.86 | 0.978 | 1.00 |
| + bank accounts | 0.979 | 0.87 | 0.982 | 0.93 |
| Full | 0.932 | 0.89 | 0.971 | 0.81 |

### F. RQ6: Which model gives the best balance?

Table VII brings the checks together.

- **Prediction:** LightGBM and XGBoost were tied and best overall and for thin-file borrowers.
- **Fairness and calibration:** random forest was slightly less accurate for thin-file borrowers (0.755) but best calibrated, and it kept thin-file borrowers flagged less often than others, with the smallest age gap.

So there is a trade-off between overall prediction and fairness to thin-file borrowers, and no model was best on every check.

**TABLE VII. SUMMARY OF CHECKS, FULL FEATURE SET**

| Model | ROC-AUC, all | ROC-AUC, thin-file | ECE, thin-file | Thin-file FPR gap | Age FPR gap, thin-file |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.830 | 0.744 | 0.007 | +0.001 | 0.372 |
| Random forest | 0.831 | 0.755 | 0.004 | −0.108 | 0.187 |
| XGBoost | 0.852 | 0.763 | 0.006 | +0.025 | 0.431 |
| LightGBM | 0.852 | 0.763 | 0.010 | +0.075 | 0.515 |

## V. Decision-Support Prototype

The findings were built into a web prototype for bank officers. It fits two LightGBM models on the same training applicants:

- **Application only:** 16 application fields.
- **With past records:** the same 16 fields plus 13 behavioural inputs and 5 has-record flags.

The officer enters the application and, optionally, each type of record. A type's inputs appear only when it is ticked; a type that is not ticked is sent as "no record", as in training.

**Accuracy.** On the test applicants, the application-only model reached ROC-AUC 0.675 (0.724 for thin-file applicants). The model with past records reached 0.816 (0.760 for thin-file applicants), with thin-file ECE 0.008.

**Risk levels.** Estimates below 3.5 percent are "Lower", from 3.5 to 5 percent "Average", and 5 percent or more "Higher". Among test applicants, 0.8 percent of "Lower", 2.5 percent of "Average" and 7.4 percent of "Higher" applicants had payment difficulty.

**What the officer sees:**

- the estimate with and without past records;
- the main SHAP reasons, each with its data type and a stability label;
- changes to the loan that would lower the estimate;
- checks to make;
- a suggestion with its reasons.

**Stability labels.** Each reason is counted across five refits for that applicant. It is labelled "stable" if it is among the top ten in five of five refits, and "check by hand" if it is in two or fewer.

**Suggestions.** There are three:

- **give the loan:** the estimate is not "Higher" and there are no warnings;
- **check first:** any warning, or a "Higher" estimate;
- **do not give the loan as requested:** a "Higher" estimate together with a serious warning.

Serious warnings are instalments of 30 percent of income or more, or missed payments. The officer always makes the final decision.

## VI. Discussion and Limitations

**Main finding.** Behavioural data improved credit scoring mainly for borrowers who already had records. For thin-file borrowers it added little accuracy, because most of them had no other records either, and it changed how they were treated: thin-file borrowers who repaid were flagged more often once the model could see that their records were missing. Reporting accuracy for all applicants together (0.757 to 0.852 for LightGBM) would hide both effects.

**Supporting evidence from an earlier dataset.** The study was first run on Home Credit Default Risk [18], with a random split and external credit scores. There, behavioural data raised thin-file ROC-AUC by 0.028 (LightGBM, 0.018–0.037), and 94 percent of thin-file applicants had applied to the lender before. In the 2024 data only 18 percent had. Two findings held in both: previous applications helped thin-file borrowers, and bureau records gave them no gain while widening their false-positive gap. The two designs differ, so the numbers are not compared directly. But together they suggest that behavioural data helps thin-file borrowers only when they have some records with the lender.

**Implications for lenders.**

- Report results for thin-file borrowers separately.
- Treat "no record" carefully. It should not count against a borrower by itself; a separate model or a cap on its effect may be needed.
- Recalibrate on recent applicants, because default rates change over time.

**Limitations.**

1. **Lending records, not alternative data.** Tax-registry and bank-account records are the closest to alternative data, and few applicants have them. The results do not show the value of mobile-money, telecom or utility data.
2. **Few thin-file defaults.** Only 316 thin-file test applicants had payment difficulty, so thin-file intervals are about ±0.02 ROC-AUC wide.
3. **Data left out.** Weeks 0–31, two tax sources and one bank-account table were not used, because they cover limited periods.
4. **One lender, no stated country.** External validity is not established, and some fields, such as education, are masked.
5. **Reused test applicants.** The same test rows serve every comparison, without correction for multiple comparisons. Each interval should be read on its own.
6. **Stability under row resampling only.** SHAP values describe model behaviour, not causes.
7. **Partial fairness audit.** It covers only age and gender at one threshold per model.

## VII. Conclusion

This paper tested five types of behavioural data one at a time for thin-file borrowers on a split by time, and measured discrimination, calibration, fairness and explanation stability together, with paired confidence intervals.

Behavioural data improved discrimination by about 0.1 ROC-AUC for borrowers with a bureau record but not clearly for thin-file borrowers; only previous applications helped them, and only a little. It also made thin-file borrowers who repaid more likely to be flagged, because a missing record became a risk signal. Calibration held within groups but drifted over time, and explanations were stable.

A prototype shows these limits to bank officers by giving the estimate with and without past records and labelling each reason's stability. Future work will:

- test data that thin-file borrowers are more likely to have, such as mobile-money or utility payments;
- study models that do not penalise missing records;
- validate the approach at other lenders and in other countries.

## Acknowledgment

[Add acknowledgments, supervisors and funding here, or delete this section.]

## References

[1] A. Demirgüç-Kunt, L. Klapper, D. Singer, and S. Ansar, *The Global Findex Database 2021: Financial Inclusion, Digital Payments, and Resilience in the Age of COVID-19*. Washington, DC: World Bank, 2022.

[2] D. Björkegren and D. Grissen, "Behavior revealed in mobile phones predicts credit repayment," *World Bank Econ. Rev.*, vol. 34, no. 3, pp. 618–634, 2020.

[3] M. Óskarsdóttir, C. Bravo, C. Sarraute, J. Vanthienen, and B. Baesens, "The value of big data for credit scoring: Enhancing financial inclusion using mobile phone data and social network analytics," *Appl. Soft Comput.*, vol. 74, pp. 26–39, 2019.

[4] B. Zadrozny and C. Elkan, "Transforming classifier scores into accurate multiclass probability estimates," in *Proc. 8th ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.*, 2002, pp. 694–699.

[5] A. Fuster, P. Goldsmith-Pinkham, T. Ramadorai, and A. Walther, "Predictably unequal? The effects of machine learning on credit markets," *J. Finance*, vol. 77, no. 1, pp. 5–47, 2022.

[6] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Adv. Neural Inf. Process. Syst.*, vol. 30, 2017.

[7] S. Lessmann, B. Baesens, H.-V. Seow, and L. C. Thomas, "Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research," *Eur. J. Oper. Res.*, vol. 247, no. 1, pp. 124–136, 2015.

[8] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.*, 2016, pp. 785–794.

[9] G. Ke *et al.*, "LightGBM: A highly efficient gradient boosting decision tree," in *Adv. Neural Inf. Process. Syst.*, vol. 30, 2017.

[10] L. Blattner and S. Nelson, "How costly is noise? Data and disparities in consumer credit," 2021, arXiv:2105.07554.

[11] M. Hardt, E. Price, and N. Srebro, "Equality of opportunity in supervised learning," in *Adv. Neural Inf. Process. Syst.*, vol. 29, 2016.

[12] J. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, A. Smola, P. Bartlett, B. Schölkopf, and D. Schuurmans, Eds. Cambridge, MA: MIT Press, 1999, pp. 61–74.

[13] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Mach. Learn.*, 2017, pp. 1321–1330.

[14] G. W. Brier, "Verification of forecasts expressed in terms of probability," *Mon. Weather Rev.*, vol. 78, no. 1, pp. 1–3, 1950.

[15] N. Bussmann, P. Giudici, D. Marinelli, and J. Papenbrock, "Explainable machine learning in credit risk management," *Comput. Econ.*, vol. 57, no. 1, pp. 203–216, 2021.

[16] S. Krishna, T. Han, A. Gu, J. Pombra, S. Jabbari, S. Wu, and H. Lakkaraju, "The disagreement problem in explainable machine learning: A practitioner's perspective," 2022, arXiv:2202.01602.

[17] Home Credit Group, "Home Credit – Credit Risk Model Stability," Kaggle competition, 2024. [Online]. Available: https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability

[18] Home Credit Group, "Home Credit Default Risk," Kaggle competition, 2018. [Online]. Available: https://www.kaggle.com/competitions/home-credit-default-risk

[19] J. Quiñonero-Candela, M. Sugiyama, A. Schwaighofer, and N. D. Lawrence, Eds., *Dataset Shift in Machine Learning*. Cambridge, MA: MIT Press, 2009.

[20] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York: Chapman & Hall, 1993.
