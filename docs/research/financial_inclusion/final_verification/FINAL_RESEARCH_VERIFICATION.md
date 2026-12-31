# Component 02 · Final verification

**Status — core profiling verified for a research demonstration.** The direct explanation is supported by numerical checks. Assistance prediction remains experimental. The evidence does not justify credit decisions or production deployment.

The audit preserved earlier implementations, model parameters, holdouts and source reports. No new model was fitted. Separate verification scripts read the supplied CSV, PDF, manifests, centers, saved predictions and explanation artifacts. A single replay of the unchanged assistance probability function supplied missing test curves and subgroup diagnostics. Shared metrics matched the archived test report. No candidate or threshold was selected using that replay.

|Area|Disposition|
|---|---|
|Data, splits and routing|Reconstructed both eligible populations. Zero shared test-to-training transfers. Survey-to-form wording remains a proxy for derived fields.|
|Scores, clustering and gaps|Verified saved scores and four-center assignment. Recalculated K-Means comparisons. Ward and mixture metrics have partial verification only.|
|Experiment 04|Recalculated five-fold and test metrics from archived predictions and verified logit contributions.|
|Experiment 05|Checked exact margin contributions and assistance probabilities. Combined development rule falls below .65 balanced accuracy.|
|Integration|Ten real Chromium scenarios passed on temporary loopback FastAPI with PostgreSQL deliberately offline. An invalid routed submission returned 422. Targeted regression run passed 35 tests with two deselected.|

The browser followed demo login, dashboard and existing assessment navigation. It exercised all four profiles, FI account exclusion, mobile-only access, no phone, incomplete and sparse inputs, direct reports, uncertain abstention and estimates with complete or partial profiling. It compared both APIs and checked displayed scores, missing values, gaps, contributions, status and recommendations. Responses indicated no recording, no case or recording requests were observed and progress stayed unchanged. No live lending workflow was authorized or evaluated.

## Reading order

1. [Findings](FINAL_RESEARCH_FINDINGS.md) and [experiment comparison](EXPERIMENT_04_VS_05.md)
2. [Methods](FINAL_METHODOLOGY.md) and [feature dictionary](FINAL_FEATURE_SELECTION.csv)
3. [Results](FINAL_EXPERIMENTAL_RESULTS.md), [model metrics](FINAL_MODEL_COMPARISON.csv) and [paper tables](PAPER_READY_TABLES.md)
4. [Limitations and publication checks](RESEARCH_LIMITATIONS.md)
5. [Evidence and reproduction guide](PAPER_EVIDENCE_INDEX.md), [figures](../../../../outputs/financial_inclusion/final_verification/FIGURES.pdf) and [workbook](../../../../outputs/financial_inclusion/final_verification/TABLES.xlsx)
