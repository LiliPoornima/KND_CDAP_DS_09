# Fairness-Stable and Explainable Behavioural-Data Credit Scoring for Thin-File Borrowers

**Authors:** [Author name], [Department], [Organization], [City, Country], [email or ORCID]

---

***Abstract*—Borrowers without a credit bureau record, known as thin-file borrowers, are often scored with little information or excluded from formal credit. Lenders can turn to other repayment records, but studies of such data usually report accuracy for all applicants together and add every new data source at once. This paper tests five types of behavioural data one at a time on the Home Credit Default Risk dataset of 307,511 loan applications. The five types are credit bureau records, previous applications, instalment payments, store and cash loans, and credit card use. For each type, it measures four properties separately for thin-file borrowers: discrimination, probability calibration, group fairness, and the stability of SHAP explanations when the model is retrained. Four models are compared, with paired bootstrap confidence intervals. Behavioural data raised the area under the ROC curve by 0.025 for thin-file borrowers with LightGBM, compared with 0.015 for borrowers with a bureau record, and all four models showed a larger gain for thin-file borrowers. Store and cash loan records, instalment payments and previous applications gave the largest gains. Calibration remained good for thin-file borrowers. However, thin-file borrowers who repaid were flagged more often than other borrowers who repaid, and large age gaps remained. Feature rankings were stable across refits, but the ten most important features changed more as data types were added. The results are turned into a decision-support prototype for bank officers that shows, for each reason, how stable it is.**

***Keywords*—credit scoring, thin-file borrowers, financial inclusion, behavioural data, fairness, calibration, explainable machine learning, SHAP**

---

## I. Introduction

About 1.4 billion adults worldwide have no account at a financial institution, and many more have no formal credit record [1]. When a lender checks a credit bureau for such an applicant, it finds nothing. These applicants are called *thin-file* borrowers. Without a record, a lender may reject them, price their loans higher, or rely on a few application details. All of these can keep creditworthy people out of formal credit.

One proposed answer is to use other data about the borrower's behaviour: mobile phone use [2], [3], payments, or repayment records held outside the bureau. Bureaus in many countries cover only some lenders, so a borrower can have a real repayment history that the bureau does not see. Examples are records at the lending bank itself, at microfinance lenders, or for store credit.

Most studies of such data have three gaps:

- They report accuracy for all applicants together, so it is not clear whether thin-file borrowers gain.
- They add all new data at once, so it is not clear which type of data helps.
- They rarely check, for thin-file borrowers specifically, whether the extra data keeps probabilities calibrated, treats groups fairly, and gives explanations that would survive retraining.

These checks matter. A lender sets prices from calibrated probabilities [4], and fairness gaps can widen as models become more flexible [5]. Explanations shown to a loan officer are only useful if they do not change every time the model is retrained [6].

This paper addresses these gaps with one controlled experiment. Its contributions are:

1. A data-type ablation that adds and removes five types of behavioural data one at a time and measures the effect separately for thin-file borrowers. Thin-file is defined as having no credit bureau record.
2. For every data type, four checks evaluated together: discrimination, calibration, fairness and explanation stability. All four use paired bootstrap confidence intervals.
3. A comparison of four model families on the same rows.
4. A decision-support prototype that shows each reason's stability to the officer.

The research questions are:

- RQ1: Does behavioural data improve prediction for thin-file borrowers, and is the gain different from that for other borrowers?
- RQ2: Which data type helps most?
- RQ3: Are risk estimates for thin-file borrowers calibrated?
- RQ4: Are thin-file borrowers treated fairly, and how do age and gender gaps change?
- RQ5: Are SHAP explanations stable when the model is retrained?
- RQ6: Which model gives the best balance across these checks?

## II. Related Work

**Credit scoring models.** Benchmark studies show that gradient-boosted trees and ensembles usually rank risk better than logistic regression on tabular credit data [7]. This study uses gradient-boosting libraries such as XGBoost [8] and LightGBM [9], and keeps logistic regression as the traditional baseline.

**Alternative and behavioural data.** Mobile phone records have been shown to predict repayment for borrowers without a credit history [2], [3]. These studies show that the data has value, but they usually report results for the whole population and add the new data as one block. Removing one source at a time and studying thin-file borrowers separately is less common.

**Fairness in credit.** Machine learning can change how gains and losses are shared across groups. Fuster et al. found that more flexible models benefit some groups more than others [5]. Blattner and Nelson showed that scores are noisier for borrowers with thin records, which makes lending decisions for them less efficient [10]. This study measures error-rate gaps, as in equality of opportunity [11], between thin-file and other borrowers, and across age and gender.

**Calibration.** A risk estimate is calibrated if, among applicants given a probability *p*, a share *p* default. Platt scaling [12] is a standard correction. Expected calibration error (ECE) [13] and the Brier score [14] measure the result.

**Explanations and their stability.** SHAP values [6] are widely used to explain credit models [15]. However, different explanation methods and models can disagree [16]. Stability under retraining is rarely checked for the borrowers who most need an explanation.

## III. Data and Methods

### A. Dataset and thin-file definition

The Home Credit Default Risk dataset [17] has 307,511 loan applications. 24,825 of them (8.07 percent) had payment difficulty on early instalments. The applications were split, stratified by outcome, into 215,257 training, 30,751 validation and 61,503 test applicants.

An applicant is **thin-file** if they have no record in the credit bureau table. In the test set there are 8,776 thin-file applicants (14.3 percent). Of these, 10.1 percent had payment difficulty, against 7.7 percent of the other applicants.

### B. Feature sets and data types

Behavioural features are aggregated from the linked tables using only information available at the time of application. A missing record is stored as zero, together with a has-record flag. The feature sets are:

- **Application only:** 20 fields from the application form.
- **Conventional:** 124 features, made up of application details, external credit scores and credit-enquiry counts.
- **Full:** 199 features, the conventional set plus 75 behavioural features.

The 75 behavioural features belong to five types:

| Data type | Features |
|---|---:|
| Credit bureau records | 24 |
| Previous applications at the lender | 12 |
| Instalment payments | 11 |
| Store and cash loans | 14 |
| Credit card use | 14 |

Each type is tested in two ways:

- **Added:** the conventional set plus that one type.
- **Removed:** the full set minus that one type.

Together with application only, conventional and full, this gives 13 feature sets.

### C. Models and training

**Models.** LightGBM is run on all 13 feature sets. Logistic regression, random forest and XGBoost are run on the application-only, conventional and full sets.

**Training.** Settings for each model are chosen from a small grid by validation ROC-AUC. No class weights are used, because they distort probabilities. Each model's probabilities are then corrected by Platt scaling fitted on the validation applicants. Age and gender are not model inputs; they are used only in the audit.

### D. Evaluation

**Discrimination and calibration.** Discrimination is measured by the area under the ROC curve (ROC-AUC). Calibration is measured by the Brier score and by ECE with ten equal-width bins:

ECE = Σ_b |Σ_{i∈b} p_i − Σ_{i∈b} y_i| / N, (1)

where *p_i* is the predicted probability, *y_i* the outcome, and *N* the number of applicants. Mean bias, the mean predicted probability minus the observed rate, shows whether risk is over- or underestimated.

**Fairness.** Every model flags the same 30 percent of applicants as higher risk. The threshold is chosen on the validation applicants. Using the same flagged share means that differences in the gaps do not come from different flagging rates. The false-positive rate (FPR) is the share of applicants who repaid but were flagged. The thin-file gap is

Gap = FPR_thin − FPR_record, (2)

where FPR_thin is the rate for thin-file applicants and FPR_record the rate for applicants with a bureau record. Age (six bands) and gender gaps are the largest minus the smallest group rate. They are also measured within thin-file applicants. A group needs at least 30 applicants to be included.

**Explanation stability.** Each feature set is refitted five times, on different stratified 70 percent samples of the training data. Each refit explains the same 1,000 thin-file and 1,000 other test applicants with exact LightGBM SHAP values. For each pair of refits, three measures are computed:

- the Spearman correlation of mean absolute SHAP values;
- the Jaccard overlap of the ten most important features;
- the cosine similarity of the SHAP matrices.

**Uncertainty.** All intervals are 95 percent percentile intervals from 1,000 bootstrap resamples of the test applicants, stratified by outcome and borrower type, with seed 42. The same resamples are used for every model and feature set, so differences between them are paired. No correction for multiple comparisons is applied.

## IV. Results

### A. RQ1: Does behavioural data help thin-file borrowers?

Table I gives ROC-AUC with the conventional and full sets. For all four models, behavioural data helped thin-file borrowers about twice as much as borrowers with a bureau record. With LightGBM, the gain was 0.025 for thin-file borrowers and 0.015 for others. With application details only, LightGBM reached 0.713 for thin-file borrowers.

**TABLE I. ROC-AUC FOR THIN-FILE BORROWERS AND GAIN FROM BEHAVIOURAL DATA**

| Model | Thin-file, conventional | Thin-file, full | Gain, thin-file (95% CI) | Gain, with record (95% CI) |
|---|---:|---:|---:|---:|
| Logistic regression | 0.713 | 0.746 | 0.032 (0.024–0.040) | 0.017 (0.014–0.020) |
| Random forest | 0.712 | 0.744 | 0.032 (0.021–0.044) | 0.013 (0.009–0.017) |
| XGBoost | 0.743 | 0.769 | 0.026 (0.017–0.036) | 0.014 (0.011–0.017) |
| LightGBM | 0.743 | 0.768 | 0.025 (0.016–0.035) | 0.015 (0.011–0.018) |

### B. RQ2: Which data type helps most?

Table II gives the change in ROC-AUC when each type is added to the conventional set or removed from the full set (LightGBM).

- **Store and cash loans** gave the largest gain for thin-file borrowers when added (0.014), followed by instalment payments (0.011) and previous applications (0.009).
- **Credit card use** gave a smaller gain, with an interval that includes zero.
- **Credit bureau records** helped only borrowers who had them, as expected.
- **Removing any one type** from the full set cost little, because the types carry overlapping information.

**TABLE II. CHANGE IN ROC-AUC BY DATA TYPE (LIGHTGBM)**

| Data type | Added, thin-file | Added, with record | Removed, thin-file | Removed, with record |
|---|---:|---:|---:|---:|
| Store and cash loans | +0.0142ᵃ | +0.0041ᵃ | −0.0038 | −0.0031ᵃ |
| Instalment payments | +0.0110ᵃ | +0.0021 | −0.0047 | −0.0031ᵃ |
| Previous applications | +0.0090ᵃ | +0.0040ᵃ | −0.0050ᵃ | −0.0018 |
| Credit card use | +0.0037 | +0.0015 | −0.0017 | −0.0027ᵃ |
| Credit bureau records | −0.0018 | +0.0029ᵃ | +0.0010 | −0.0077ᵃ |

ᵃ The 95% paired bootstrap interval excludes zero.

### C. RQ3: Are thin-file estimates calibrated?

After Platt scaling, calibration was good for thin-file borrowers (Table III). Every model slightly underestimated their risk, by 0.1 to 1.1 percentage points. Behavioural data clearly reduced thin-file ECE for logistic regression and random forest. For XGBoost and LightGBM, the change had an interval that included zero.

**TABLE III. CALIBRATION FOR THIN-FILE BORROWERS, FULL FEATURE SET**

| Model | ECE, thin-file | ECE, with record | Brier, thin-file | Mean bias, thin-file |
|---|---:|---:|---:|---:|
| Logistic regression | 0.011 | 0.004 | 0.083 | −0.011 |
| Random forest | 0.003 | 0.003 | 0.083 | −0.001 |
| XGBoost | 0.004 | 0.004 | 0.081 | −0.002 |
| LightGBM | 0.004 | 0.004 | 0.081 | −0.003 |

### D. RQ4: Are thin-file borrowers treated fairly?

**Thin-file gap.** With the same 30 percent of applicants flagged, thin-file borrowers who repaid were flagged more often than other borrowers who repaid (Table IV). Part of this reflects their higher recorded difficulty rate, but the gap applies to people who repaid.

**Effect of behavioural data.** Adding behavioural data widened the thin-file gap for logistic regression, random forest and XGBoost, and narrowed it for LightGBM. For LightGBM, adding instalment payments alone narrowed the gap by 0.011 (95% CI 0.004–0.019), and adding store and cash loans alone narrowed it by 0.009 (0.002–0.016).

**Age and gender.** Within thin-file borrowers, the age gap in FPR was between 0.33 and 0.46. Behavioural data did not change it clearly: every interval included zero.

**TABLE IV. FALSE-POSITIVE RATES AT A 30% FLAGGED SHARE, FULL FEATURE SET**

| Model | FPR, thin-file | FPR, with record | Thin-file gap | Change from conventional (95% CI) | Age gap, thin-file | Gender gap, thin-file |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.328 | 0.257 | 0.071 | +0.017 (0.009–0.024) | 0.333 | 0.105 |
| Random forest | 0.369 | 0.250 | 0.119 | +0.051 (0.043–0.060) | 0.462 | 0.087 |
| XGBoost | 0.362 | 0.248 | 0.115 | +0.022 (0.013–0.030) | 0.432 | 0.105 |
| LightGBM | 0.355 | 0.248 | 0.107 | −0.011 (−0.019 to −0.002) | 0.427 | 0.122 |

### E. RQ5: Are explanations stable?

Table V gives stability across five LightGBM refits.

- **Rankings were stable:** rank correlations were above 0.93 for every feature set.
- **The ten most important features were less stable.** Their overlap fell from 1.00 with application details only to 0.84 for thin-file borrowers and 0.68 for others with the full set. Each new data type brings correlated features that swap places between refits; instalment payments did this most.

The largest SHAP feature for both borrower types was the mean external credit score. It accounted for 13.5 percent of total importance for thin-file borrowers and 12.0 percent for others. Behavioural features accounted for 40 percent of total importance for thin-file borrowers.

**TABLE V. EXPLANATION STABILITY ACROSS FIVE REFITS (LIGHTGBM)**

| Feature set | Rank corr., thin-file | Top-10 overlap, thin-file | Rank corr., with record | Top-10 overlap, with record |
|---|---:|---:|---:|---:|
| Application only | 0.968 | 1.00 | 0.975 | 1.00 |
| Conventional | 0.952 | 0.93 | 0.954 | 1.00 |
| + bureau records | 0.939 | 0.83 | 0.954 | 0.84 |
| + previous applications | 0.952 | 0.85 | 0.950 | 0.79 |
| + instalment payments | 0.951 | 0.76 | 0.955 | 0.76 |
| + store and cash loans | 0.953 | 0.89 | 0.954 | 0.84 |
| + credit card use | 0.955 | 1.00 | 0.954 | 0.84 |
| Full | 0.947 | 0.84 | 0.954 | 0.68 |

### F. RQ6: Which model gives the best balance?

Table VI brings the checks together.

- **Prediction:** LightGBM and XGBoost were tied. For thin-file borrowers, XGBoost minus LightGBM was 0.001 (95% CI −0.004 to 0.006). Both were about 0.02 better than logistic regression and random forest.
- **Fairness:** logistic regression had the smallest thin-file and age gaps, but predicted less well than the boosted models.

So there is a trade-off between prediction and these fairness gaps, and no model was best on every check.

**TABLE VI. SUMMARY OF CHECKS, FULL FEATURE SET**

| Model | ROC-AUC, all | ROC-AUC, thin-file | ECE, thin-file | Thin-file FPR gap | Age FPR gap, thin-file |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.769 | 0.746 | 0.011 | 0.071 | 0.333 |
| Random forest | 0.764 | 0.744 | 0.003 | 0.119 | 0.462 |
| XGBoost | 0.781 | 0.769 | 0.004 | 0.115 | 0.432 |
| LightGBM | 0.781 | 0.768 | 0.004 | 0.107 | 0.427 |

## V. Decision-Support Prototype

The findings were built into a web prototype for bank officers. It fits two LightGBM models on the same training applicants:

- **Application only:** 20 application fields.
- **With behaviour:** the same 20 fields plus 11 behavioural inputs and 5 has-record flags.

The officer enters the application and, optionally, each type of record. A type that is not entered is sent as "no record", as in training.

**Accuracy.** On the test applicants, the application-only model reached ROC-AUC 0.702 (0.714 for thin-file applicants). The model with behaviour reached 0.730 (0.728 for thin-file applicants), with ECE 0.003.

**Risk levels.** Applicants with an estimate below 7 percent are "Lower", from 7 to 10 percent "Average", and 10 percent or more "Higher". Among test applicants, 3.9 percent of "Lower", 8.2 percent of "Average" and 18.0 percent of "Higher" applicants had payment difficulty.

**What the officer sees:**

- the estimate with and without behavioural data;
- the main SHAP reasons, each with its data type and a stability label;
- changes that would lower the estimate;
- checks to make;
- a suggestion with its reasons.

**Stability labels.** Each reason is counted across five refits for that applicant. It is labelled "stable" if it is among the top ten in five of five refits, and "check by hand" if it is in two or fewer.

**Suggestions.** There are three:

- **give the loan:** the estimate is not "Higher" and there are no warnings;
- **check first:** any warning, or a "Higher" estimate;
- **do not give the loan as requested:** a "Higher" estimate together with a serious warning.

Serious warnings are instalments of 30 percent of income or more, or missed payments. The officer always makes the final decision.

## VI. Discussion and Limitations

**Main finding.** Repayment records held outside the bureau can substitute for a missing bureau record. Thin-file borrowers gain more from them than other borrowers, without loss of calibration. The gain does not come for free, however:

- for three of the four models, thin-file borrowers who repaid were flagged more often after behavioural data was added;
- large age gaps remained;
- the ten most important reasons became less stable as data types were added.

Reporting accuracy alone would hide all three of these effects.

**Limitations.**

1. **The data are lending records, not alternative data such as mobile money or utility payments.** The results show what such records add when the bureau has none. They do not show the value of non-financial data.
2. **Thin-file borrowers are not new to the lender.** About 94 percent of thin-file test applicants had applied to the lender before. The results therefore apply where the lender or other non-reporting sources hold a history that the bureau does not. In countries where the bureau covers almost every lender, true thin-file applicants will have few such records, and the application-only result is the relevant one.
3. **One dataset.** The data come from one lender and one period, with no stated country. External validity is not established.
4. **The test applicants are reused for every comparison, without correction for multiple comparisons.** Each interval should be read on its own.
5. **Stability is measured over training-row resampling only.** It does not cover new time periods or populations, and SHAP values describe model behaviour, not causes.
6. **The fairness audit is partial.** It covers only age and gender at one flagged share.
7. **Light tuning.** Model settings were tuned on a small grid. Wider tuning may raise all scores slightly.

## VII. Conclusion

This paper tested five types of behavioural data one at a time for thin-file borrowers, and measured discrimination, calibration, fairness and explanation stability together, with paired confidence intervals.

Behavioural data improved discrimination for thin-file borrowers more than for others and kept probabilities calibrated. Store and cash loan records, instalment payments and previous applications helped most. Thin-file borrowers who repaid were still flagged more often than others, age gaps stayed large, and explanations became less stable as data were added.

A prototype shows these limits to bank officers by labelling each reason's stability. Future work will:

- validate the approach on a second dataset and on later periods;
- test genuine non-financial data;
- study applicants who are new both to the bureau and to the lender.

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

[17] Home Credit Group, "Home Credit Default Risk," Kaggle competition, 2018. [Online]. Available: https://www.kaggle.com/competitions/home-credit-default-risk
