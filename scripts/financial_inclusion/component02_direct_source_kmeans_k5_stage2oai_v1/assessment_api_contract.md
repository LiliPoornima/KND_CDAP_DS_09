# Component 02 direct-source assessment API contract

**Contract version:** `component02_direct_source_kmeans_k5_stage2oai_v1`  
**Conceptual route:** `POST /api/component02/v2/assess` (not implemented)

This contract is additive documentation for the existing FinSight case flow.
The request carries the existing `case_id` and may carry the Component 01
assessment reference. Authentication remains the application's existing
officer authentication; this contract defines no login, registration, or
identity store.

## Request

The normative JSON Schemas are `contract_request.schema.json` and
`contract_response.schema.json`. The request accepts direct questionnaire
responses only. It rejects client-supplied `internet_use`, `saved`, dimension
scores, profiles, SHAP, gaps, and recommendations.

Every source response is an envelope:

```json
{"state": "ANSWERED", "source_code": 1}
```

Allowed states are `ANSWERED`, `MISSING`, `NOT_ASKED`, `NOT_APPLICABLE`,
`DON'T_KNOW`, and `REFUSED`. The original integer response code is required
for `ANSWERED`, `DON'T_KNOW`, and `REFUSED`; it is null for the other states.
The source-specific code domain is validated server-side (for example, FIN
DK/refusal are 3/4 while connectivity-item DK/refusal are usually 8/9).
States must not be collapsed in storage or response serialization.

The `responses` object contains the direct items used by the candidate design:

- Connectivity: CON1, CON9, CON12, CON24, CON25.
- Access: FIN1, FIN2.
- Digital use and route parent: FIN13/WP19480_R, FIN25E_2, FIN26A, FIN26B. Keep WP19480_R_F separate; it is a filtered construction from WP19479_R and WP19480_R, not the WP19480_R parent. WP19479_R is needed only if reproducing that construction, which this candidate design does not do.
- Safety: CON18, CON19, CON21, CON23.
- Resilience: FIN17A, FIN17B, FIN17C, FIN17F, FIN18, FIN24, FIN24A, FIN24B.

Derived features are server-side only:

- `internet_use` is derived from CON24/CON25 source responses. It is Yes if
  either eligible direct response is Yes; No only when an explicit No response
  establishes non-use; DK, refusal, missing, or an unavailable route produces
  unavailable rather than No. This conservative v1 behavior intentionally
  does not reproduce the labelled `internet_use` output for the 259 explicit
  CON25 DK/refusal responses that the published binary construction maps to 0.
- `saved` is Yes if a route-valid source item is Yes. It is No only when all
  applicable source items and the FIN18 catch-all establish No through the
  official route; unresolved route, DK/refusal, missing, or incomplete
  coverage leaves it unavailable.

The request carries questionnaire/country context, including a versioned
`fin24a_benchmark_id`. The source wording in the available questionnaire uses
a local-currency emergency amount; a cross-economy amount must not be silently
reused. The benchmark registry and localization still require authoritative
source validation.
For historical-data reconciliation, resolve the official M24 mobile-money
availability flag from the country/wave metadata; unknown module coverage
must not be treated as a respondent No or used to complete `saved`.

## Conditional routes

The server applies these Global Findex questionnaire conditions:

| Item | Ask condition |
|---|---|
| CON9, CON12, CON18, CON21 | CON1 = Yes |
| CON19 | CON18 = Yes (the PDF filter is WP24041=1) |
| CON23 | Total sample in the questionnaire; raw labelled data are owner-only, so this source conflict is surfaced |
| CON25 | CON24 is 2, 3, or 4 |
| FIN25E_2, FIN26A, FIN26B | FIN1 = Yes OR FIN2 = Yes OR WP19480_R = Yes |
| FIN17B | WP19480_R = Yes |
| FIN17F | FIN17A = Yes OR FIN17B = Yes |
| FIN18 | FIN17A/B/C/F are all not Yes, with route and state completeness established |
| FIN24A | FIN24 source code is 1 through 6 |

An eligible item left blank is `MISSING`; an item excluded by a verified
condition is `NOT_ASKED` or `NOT_APPLICABLE`. An unknown parent does not
authorize a No or a fabricated route. Official source scripts distinguish
WP19479_R (FIN12), WP19480_R (FIN13/route source), and a filtered
WP19480_R_F constructed from the WP19479_R and WP19480_R sources. The v1
contract accepts the direct WP19480_R route response; it never treats
WP19480_R_F as that source. The labelled
cohort contains none of these route-source columns, so historical respondent
eligibility and route-complete scores remain unavailable until a source extract
or field responses provide them.

## Response and gates

All five dimension-score keys are returned. A dimension value is null with an
explicit status/reason unless it has at least two valid mapped indicators.
Scores are unweighted means of candidate 0–1 item maps. The mappings in
`assessment.py` are research candidates and require field/construct validation.

A cluster profile is returned only if all five scores are valid and the
server-loaded K-Means artifact is independently validated for this exact
research and score-contract version. SHAP is returned only from the new
validated MLP surrogate trained against that new clustering and using a newly
generated background. Dimension gaps/recommendations are returned only with
all five scores and a validated v1 recommendation reference whose score
contract matches; no unvalidated default gap threshold is used.

The request/response schema does not authorize the production route to be
implemented before source blockers, field coverage, and model validation close.
