# Component 02 direct-source research pipeline

Version: `component02_direct_source_kmeans_k5_stage2oai_v1`

This is a separate research pipeline and draft application contract. It does not replace the validated legacy pipeline, add an API route, change the React application, or create a new login flow.

## Stage scripts

1. `01_validate_source_questions.py` — input columns, response domains, source coverage, and internet-use reconciliation.
2. `02_validate_response_routes.py` — source-route checks, parent availability, and economy/module coverage.
3. `03_construct_revised_features.py` — conservative `internet_use` and route-complete `saved` from explicit response-state records.
4. `04_calculate_dimension_scores.py` — candidate 0–1 scores, unweighted within-dimension means, minimum two valid indicators.
5. `05_audit_respondent_economy_coverage.py` — valid-score and missingness summaries by respondent/economy.
6. `06_analyze_dimension_distributions.py` — distributions and Pearson correlations.
7. `07_compare_kmeans_k4_k5.py` — fresh StandardScaler and K-Means fits for k=4 and k=5.
8. `08_validate_cluster_stability_profiles.py` — multi-seed adjusted Rand index and cluster score profiles.
9. `09_train_mlp_surrogate.py` — fresh MLP candidate with stratified cross-validation against new k=5 labels.
10. `10_generate_shap_explanations.py` — new-background SHAP, gated on independent surrogate acceptance.
11. `11_validate_recommendation_references.py` — requires a new validated v1 reference; legacy references and implicit thresholds are rejected.

Run a stage from the repository root with:

```powershell
python -m scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.01_validate_source_questions
```

Stage 3 requires an explicitly routed response table at
`data/financial_inclusion/research/component02_direct_source_kmeans_k5_stage2oai_v1/route_validated_responses.csv`.
Stage 4 writes the candidate score table to
`data/financial_inclusion/research/component02_direct_source_kmeans_k5_stage2oai_v1/dimension_scores_candidate.csv`.
Stage 5 can audit partial score coverage; stages 6–10 fail closed unless the
same table carries all five complete v1 scores. Stage 3 also requires
`route_validated_responses.csv`, containing explicit `variable__state` and
`variable__code` fields for every direct item. Raw CSV blanks are never
automatically converted into a response state.

## Current evidence gate

Stages 1–2 can audit the available labelled file, but they report blockers:
direct FIN1 and mobile-money source/route fields are absent. Official scripts
distinguish WP19480_R (the route parent) from WP19480_R_F (a filtered
construction); the v1 contract accepts and routes on WP19480_R directly rather
than treating the constructed field as an alias. Historical digital-use
eligibility still cannot be reconstructed without the absent source responses.
The CON23 raw universe conflicts with the questionnaire;
source completeness for `saved` is not route-verifiable, and the historical
FIN17B construction also needs the official M24 economy/wave availability
metadata. Therefore there is no valid five-dimensional training cohort.
Stages 3–11 are prepared but
must not be run against the legacy cohort or legacy artifacts.

The 16-indicator register and the exact candidate maps are in
`assessment.py`. These are a research scoring proposal, not a validated
measurement scale. Ordinal spacing, equal item weighting, minimum coverage,
country measurement invariance, gap cutoffs, and recommendation content require
empirical and field-pilot validation.

## Model boundary

The new K-Means models, scaler, MLP, SHAP background/explainer, dimension
references, gap thresholds, and recommendations must all be generated under
this version. A candidate output is not a validated artifact. No old centroid,
MLP, SHAP background, dimension mean, or recommendation reference may be
loaded for the revised score contract.

See `assessment_api_contract.md` for the conceptual request/response shape.
