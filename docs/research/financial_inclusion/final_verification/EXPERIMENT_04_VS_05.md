# What changed between experiments

**Final decision.** Use Experiment 05 Pathway 01 for the primary interface and paper. Keep Experiment 04 for comparison and its existing authorized case workflow. Reserve the two-pathway demonstration for explicit research comparison. Experiment 04's 99.96% agreement concerns generated labels. The exploratory assistance model's .661 test ROC-AUC measures discrimination of a separate observed response. Direct SHAP fidelity is measured by numerical reconstruction of the fixed profile contrast.

Both versions retain the same original centers. The [adult-only candidate](ADULT_ONLY_SENSITIVITY_ANALYSIS.md) achieved adjusted Rand agreement .84285 with frozen assignments on shared adults. Its silhouette was .3497 versus .3527 for frozen centers on the same sample. The changed P02/P03 boundary and absence of independently established applicant benefit support keeping the refit as sensitivity evidence.

|Question|Experiment 04|Experiment 05|
|---|---|---|
|Objective|Summarize inclusion and test reproduction of generated profiles|Explain the assignment itself and separately investigate reported assistance|
|Profile inputs and scores|17 fields, five equal-scale dimensions|Same fields, mappings, eligibility and reference|
|Partition|Four frozen K-Means centers|Same centers, 50,000/50,000 development assignments agree, identical scores and gap logic|
|Explanation|Linear SHAP on class logits of an additional logistic classifier|Exact fixed winner versus runner-up squared-distance contrast|
|Fidelity|Three classifier disagreements in 8,525 test cases are possible despite exact logit attribution|Exact for the chosen pair including close assignments, conditional on fixed centers|
|Median routine time per case|0.0494 ms|0.0338 ms|
|Dependencies|Production assignment already uses centroids. Surrogate explanation requires a second fitted model.|Only centers and development summary for profile explanation. Optional assistance adds a separate trained artifact and policy.|
|Partial cases|Available dimensions and evidence without a complete profile|Same principle, independent eligibility allows direct help reports or supported estimates|
|Support|Rule-based guidance on individual gaps|Also offers guidance from reports or uncertain estimates. Actual benefit untested.|
|Main risk|Mistaking agreement for prediction of real outcomes|Mistaking a geometric contrast for confidence or a weak survey estimate for a person's preference|

Times cover five repetitions on the same 2,000 development cases, excluding network and interface time. Implementations perform different work. No general speed advantage is claimed.

Retain the shared profile pipeline and Experiment 05 direct explanation. Keep the surrogate as a fidelity benchmark and assistance prediction as an exploratory result. Comparing the two classification accuracies would conflate different targets.
