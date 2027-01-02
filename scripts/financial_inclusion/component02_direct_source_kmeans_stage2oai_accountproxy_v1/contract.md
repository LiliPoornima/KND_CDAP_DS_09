# Component 02 account-proxy assessment contract

Contract version: `component02_direct_source_kmeans_stage2oai_accountproxy_v1`  
Score contract: `equal_item_mean:min_1_v1`

This is a versioned research contract only. It does not alter the Component 02
React UI, Component 01, the legacy dashboard, login, or case workflow.

## Request

Use [contract_request.schema.json](./contract_request.schema.json). Preserve the
existing FinSight `case_context` (`case_id`, optional Component 01 assessment
ID, and applicant reference). `questionnaire_context` must identify the
country, questionnaire version, localized FIN24A benchmark, provenance of
`account_fin`, and authoritative economy/wave M24 mobile-money availability.

`responses` contains source responses as `{ "state": ..., "source_code": ... }`.
The supported states are `ANSWERED`, `MISSING`, `NOT_ASKED`,
`NOT_APPLICABLE`, `DON'T_KNOW`, and `REFUSED`. Do not collapse these states.
Question codes are retained for answered, DK, and refused responses.

The request carries direct questionnaire variables, including `fin1` and
`wp19480_r` as route parents. `account_fin` is not a direct question or FIN1 alias: the request accepts only
the published `GLOBAL_FINDEX_ACC24FIN` construct and provenance. The current
labelled file has the published `acc24fin` result but not its nine component
responses. It cannot be supplied by an officer as a single direct answer.

`saved` is not accepted as an officer-entered answer. The contract derives it
from FIN17A/B/C/F and FIN18 only when the response and route states support the
result. This is deliberately stricter than using the published `saved` output
column in the Stage 12 research cohort; training/form equivalence is therefore
not established.

## Routing and derived indicators

- CON9, CON12, CON18, and CON21 are eligible only when CON1=Yes.
- CON19 is eligible only when CON18=Yes.
- CON25 is asked when CON24 is No, Don't know, or Refused. The score uses
  CON24=Yes as Yes, and uses CON25 only when CON24=No. CON24 DK/refusal,
  CON25 DK/refusal, missing, and not-asked states do not become No.
- FIN25E_2 and FIN26A/B are eligible when FIN1=Yes OR FIN2=Yes OR
  WP19480_R=Yes. Do not substitute WP19480_R_F for WP19480_R.
- FIN17B follows WP19480_R=Yes and requires authoritative M24 economy/wave
  availability. If M24 is unknown, the route and `saved` derivation remain
  unresolved. FIN17F follows FIN17A=Yes OR FIN17B=Yes.
  FIN18 follows the applicable FIN17 items being not Yes. No is not inferred
  from a skipped item, system missing, DK, refusal, or missing module metadata.
- FIN24A is eligible only for FIN24 codes 1–6 and requires a country/language
  benchmark identifier.
- CON23 follows the official questionnaire's total-sample route. The historical
  labelled field has a conflicting owner-only universe; it is not resolved by
  this contract.

Any route validation error prevents profile assignment, SHAP, gaps, and
recommendations.

## Scoring and response

Each of the five dimensions is an unweighted mean of its valid, substantively
mapped candidate indicators. At least one valid indicator is required for a
dimension score. Indicator counts accompany every score. A score is unavailable
when no valid item is available; the response must name the unavailable status.

Use [contract_response.schema.json](./contract_response.schema.json). Return all
five scores (including nulls and valid counts), all source response states,
dimension availability reasons, and explicit route issues.
Assign a K-Means profile only when all five scores are present, routing is
valid, and a newly validated model matches both versions. Return SHAP only
from a newly validated surrogate linked to that model. Return dimension gaps
and recommendations only from a matching validated recommendation reference.

The current Stage 18 outcome is not implementation-ready: source route,
constructed-variable, CON23, localization, and pilot-validation blockers
remain. Accordingly, candidate model, SHAP, gap, and recommendation artifacts
are not authorized for live use.
