# Final Component 02 implementation · Experiment 05 Pathway 01

## Decision for the paper

The primary method uses the existing 17 fields, five score formulas, four fixed K-Means centers (04.2), original descriptions and IDs, and reference means from 50,000 development respondents. Experiment 05 (05.1) explains each complete assignment against its closest alternative using additive contributions to the squared-distance difference. The explanation describes profile membership. Support suggestions use actual answers and shortfalls. No loan decision follows from these outputs.

The [adult-only analysis](ADULT_ONLY_SENSITIVITY_ANALYSIS.md) changed the leading individual gap for 0.28% of adults under a new reference. Adult refitting changed 6.01% of assignments, concentrated at P03/P02. Retain the original model and report this sensitivity. Establish applicant validity independently before considering a replacement.

The Experiment 04 classifier measures reproduction of generated labels. Pathway 02 estimates an independent survey response with modest performance and limited coverage. Both remain available for research. Neither provides primary profile explanations.

## Officer workflow

Open Component 02 from the existing authenticated dashboard. The default assessment reads the 17 conditional fields from GET /api/component02/experiment-05/form. It sends only the version and visible answered profiling fields to POST /api/component02/experiment-05/assess. The existing combined service still returns an assistance status with unknown eligibility when the ownership gate is omitted. No assistance probability is requested or displayed.

Results progress from the assigned profile to ordered gauges and reference scores, positive gaps, a plain-language comparison and signed SHAP interpretation, questionnaire evidence and response-based actions. Technical details expand to show distances, baseline, contributions and margin. The partial view distinguishes nonresponse, skipped items and unavailable phone-dependent dimensions. An unavailable score or profile is never filled with zero or an inferred label.

Research comparison opens the previous Experiment 04 workflow or the original two-pathway demonstration. Only the existing verified case workflow can record Step 2. Switching views clears preview inputs. The primary assessment is an unsaved research preview that works without Step 1 or a database case. Existing login and route protection remain in place.

## Verification and figures

After restarting the existing project launcher, the direct API on 8000 and Vite on 5173 returned matching HTTP 200 JSON schemas. The previous processes had returned HTML at both endpoints. The proxy needed no code change.

[Chromium verification](../../../../scripts/financial_inclusion/final_verification/final_ui.py) used demo login, dashboard and sidebar navigation, live development HTTP requests and the frozen inference API. Seven successful synthetic previews covered all four profiles, a close boundary, absence of a phone and mixed nonresponse. A contradictory account/card submission returned 422. The browser checked routing, gauge values, reference means, gaps, evidence, recommendations, direct contributions and comparison navigation. There were no case writes and the displayed workflow stayed at zero completed steps. [Request and result evidence](../../../../outputs/financial_inclusion/final_verification/pathway_01/verification.json).

|Suggested figure|Synthetic demonstration|
|---|---|
|[Officer page](../../../../outputs/financial_inclusion/final_verification/pathway_01/officer_page.png)|Existing Step 2 and surrounding workflow|
|[Questionnaire](../../../../outputs/financial_inclusion/final_verification/pathway_01/form.png)|All 17 fields visible under applicable routes|
|[Complete assessment](../../../../outputs/financial_inclusion/final_verification/pathway_01/connected.png)|P02 with individual shortfalls and support actions|
|[Technical details](../../../../outputs/financial_inclusion/final_verification/pathway_01/technical.png)|Signed direct contributions and assignment margin|
|[Close assignment](../../../../outputs/financial_inclusion/final_verification/pathway_01/boundary.png)|P03 with a boundary warning|
|[No personal phone](../../../../outputs/financial_inclusion/final_verification/pathway_01/phone_free.png)|Available dimensions and recommendations without assignment|
|[Mixed nonresponse](../../../../outputs/financial_inclusion/final_verification/pathway_01/missing.png)|Unanswered, unknown, declined and dependent items|

The TypeScript check and 13 Component 02 frontend tests passed. The targeted backend regression run passed 35 tests with export and holdout/SHAP tests deselected. Earlier experimental artifacts were preserved. The demonstration does not validate production authorization, database writes, fairness, applicant outcomes or the effectiveness of support recommendations.

## Reproduction

From the repository root, start both services in one PowerShell terminal. Use the existing Python environment and installed frontend dependencies.

```powershell
Set-Location frontend/web
npm.cmd run dev
```

In a second terminal at the repository root, with Playwright Chromium installed and the synthetic demo login available, run the following checks. The UI check regenerates the final screenshots and verification JSON only.

```powershell
python -X utf8 -m scripts.financial_inclusion.final_verification.final_ui
python -B -m pytest tests/financial_inclusion/experiment_05 tests/financial_inclusion/experiment_04 -q -p no:cacheprovider -k "not test_export and not test_holdout_and_shap"
Set-Location frontend/web
node node_modules/typescript/bin/tsc --noEmit
npm.cmd test -- src/component02
```

[Methodology](FINAL_METHODOLOGY.md) · [Findings](FINAL_RESEARCH_FINDINGS.md) · [Limitations](RESEARCH_LIMITATIONS.md) · [Experiment comparison](EXPERIMENT_04_VS_05.md) · [Original evidence register](PAPER_EVIDENCE_INDEX.md)
