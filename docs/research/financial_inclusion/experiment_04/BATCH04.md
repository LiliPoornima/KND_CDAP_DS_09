# Experiment 04 · Assessment API and methodological review

## Verification before integration

The development function in supervised.py reads development.csv and development_labels.csv.
It verifies direct assignments and uses five shuffled stratified folds with fold-local
scaling. Selection compares mean development macro-F1 and prefers logistic regression
within .001 of the best. Logistic led independently at .999449 versus .999081
for forest, .998792 for boosting and .998230 for the MLP. selection.json was
written at 22:28:38 on 30 December 2026, before holdout.csv at 22:29:07.
evaluate.py loads frozen artifacts without fitting. This verifies the recorded
workflow. Timestamps alone cannot exclude undocumented experiments. Batch 04
used aggregate reports only and performed no model tuning.

xai.py checks additivity against decision_function. The explanation is for the
assigned profile's raw class logit. Positive values raise that logit. Softmax
probabilities depend on all classes. Only the direct nearest centroid determines
the profile. For the three previously reported disagreements the runtime retains
distance evidence and suppresses SHAP. Missing optional SHAP has the same fallback.

### Coverage and fidelity

From outputs/financial_inclusion/experiment_04/batch03/subgroups.csv and prevalence.csv.
Retention uses all raw respondents in the group. Agreement compares the classifier
and direct assignments among the reported evaluation respondents.

| Group | Eligible / raw | Evaluation n | Agreement |
|---|---:|---:|---:|
| Sri Lanka | 672 / 1,000 | 98 | 100% |
| Paraguay | 837 / 1,000 | 122 | 99.18% |
| Income quintile 1 | 8,246 / 23,851 | 1,193 | 99.83% |
| Income quintile 5 | 16,518 / 35,549 | 2,394 | 100% |
| Age up to 24 | 13,541 / 25,252 | 2,052 | 99.95% |
| Age 65+ | 3,704 / 22,233 | 549 | 100% |
| female code 1 | 30,562 / 75,580 | 4,430 | 100% |
| female code 2 | 27,963 / 68,510 | 4,095 | 99.93% |

Economy samples range from 57 to 309 across 75 economies. Paraguay has the
lowest observed agreement with a Wilson interval of 95.50–99.86%. Sri Lanka's
interval is 96.23–100%. Its P00–P03 counts are 17, 35, 13 and 33. The largest
share (P01, 35.7%) has a wide 26.9–45.6% interval. Age retention drops from
53.6% to 16.7% across the youngest and oldest groups. Excellent fidelity among
retained respondents cannot resolve this selection bias or demonstrate fairness.

The seven regions have 106–3,719 observations, education groups 1,029–4,706,
employment groups 2,984–5,541 and urbanicity groups 3,562–4,937. The group
threshold of 30 leaves 17 education and 26 urbanicity records outside the
reported totals. Prevalence requires at least ten on both sides of each share.
Intervals are unweighted and omit survey design. No cross-economy transfer or
external applicant validation is established.

## HTTP contract

The existing FastAPI server registers a separate router under
`/api/component02/experiment-04`. Existing v1 and draft routes remain separate.

- GET /form returns the 17 fields, conditional rules, option states and version.
- POST /assess accepts stateless responses only. This endpoint is unauthenticated
  and intended for de-identified research scenarios. Do not include customer IDs.
- POST /cases/{case_id}/assess verifies the officer and existing case assignment.
  The project's verified officer provider currently returns 503. The access
  tests use dependency overrides with synthetic officers. No customer data is
  saved, no draft is updated and no credit decision system consumes this output.

Example body for either POST route

```json
{
  "scoring_schema_version": "04.1",
  "answers": {
    "con1": 1, "internet_use": 1, "con9": 1, "con12": 1,
    "account": 1, "fin2": 1, "merchantpay_dig": 1,
    "pay_utilities": 2, "receive_wages": 1, "receive_transfers": 4,
    "domestic_remittances": 3, "con18": 2, "con19": null,
    "saved": 1, "fin24": 7, "fin24a": null, "fin24b": 2
  }
}
```

Use integer codes. Omit hidden answers or use null. No activity uses the
field's not_applicable code. Optional nonresponse maps a field to unknown or
refused for null or combined answers. A contradiction or invalid input yields
422. For semantic errors inspect detail.fields. Schema errors use FastAPI's
validation list. Incomplete assessments return 200 with partial status, null
profile and evidence, and null points and gaps for missing dimensions.

AssessmentResponse in OpenAPI documents each field. Points, reference and gap
are on 0–100 scales. Distances, signed differences and SHAP input scores use
the original 0–1 feature space. Margin is runner-up distance minus nearest
distance. It expresses separation without a probability or tuned cutoff.
Report top_gaps in order. Recommendations are voluntary. Each includes its
rule, source fields, response reasons, gap when available and an officer action.
Priority goes to the two largest measured gaps. Other reported barriers can
still trigger support, including assisted access without a phone. Unknown or
skipped activities never imply a need for digital payments. No card requirement,
demographic condition or lending decision is generated.

Only the Experiment 04 form and frozen JSON artifacts are loaded. Restart the
server after replacing a release. Logs contain a generated correlation ID,
version, outcome status and explanation status. They do not persist answers.
Production use requires verified identity, protected deployment, audit storage
and local validation.

## Verification

Run from the repository root

```powershell
python -m pytest tests/financial_inclusion/experiment_04 tests/financial_inclusion/test_c02_ad_fastapi_draft_workflow.py tests/financial_inclusion/test_c02_stage2o_af5_versioned_assessment_api.py -k "not test_export and not test_holdout_and_shap" -q -p no:cacheprovider --tb=short
```

52 tests passed. The two deselected tests read reserved records. The integrated
server returned HTTP 200 for the form, health and a complete synthetic assessment.
The existing startup handler generated two FastAPI deprecation warnings.
