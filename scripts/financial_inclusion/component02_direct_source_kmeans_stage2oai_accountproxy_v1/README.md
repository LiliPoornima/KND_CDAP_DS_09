# Component 02 account-proxy research pipeline

This is a separate candidate pipeline; it does not alter the earlier strict
`component02_direct_source_kmeans_k5_stage2oai_v1` package or any validated
model artifact.

Run from the repository root, in order:

```powershell
python -m scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.12_build_feature_selected_dataset
python -m scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.13_compare_kmeans_k4_k5
python -m scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.14_validate_cluster_stability_profiles
python -m scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.15_train_mlp_surrogate
python -m scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.16_generate_new_shap_explanations
python -m scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.17_prepare_recommendation_references
python -m scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.18_validate_research_readiness
```

Stage 12 is the sole respondent-level model input. It applies the fixed 16
candidate indicators, conservative CON24/CON25 derivation, equal-item means,
and a minimum of one substantive indicator per dimension. It does not impute
answers or force a target cohort size. The reproduced output is stored under
`data/financial_inclusion/research/component02_direct_source_kmeans_stage2oai_accountproxy_v1/`.

Versioned tables and stage reports are written under
`outputs/financial_inclusion/reports/61_component02_accountproxy_v1/`.
New research models are saved in that version's separate `models/` directory.
They are exploratory candidates, not validated deployment artifacts.

The request/response contract is in [contract.md](./contract.md). Source and
route limitations are part of the output; a successful run does not close them.
