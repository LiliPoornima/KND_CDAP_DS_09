"""
Stage 2O-K: Feature code-domain and economy coverage audit

Purpose:
- Audit observed codes and missingness for the 19 selected candidates.
- Compare feature availability across economies.
- Identify special response codes and unusual/out-of-domain values.
- Bring World Bank regionwb into the economy coverage report if available.
- Do not recode, impute, scale, score, train, or remove respondents.

Run from repository root:
python scripts/financial_inclusion/c02_stage2o_k_feature_domain_economy_audit.py
"""

from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "outputs" / "financial_inclusion" / "processed" / "c02_analysis_dataset_stage2g.csv"
OUT = ROOT / "outputs" / "financial_inclusion" / "reports" / "16_feature_domain_economy_audit"

FEATURES_BY_DIMENSION = {
    "Connectivity": ["con1", "internet_use", "con9", "con12"],
    "Financial Access": ["account", "account_mob", "fin2"],
    "Digital Financial Usage": [
        "anydigpayment", "pay_utilities", "receive_wages",
        "receive_transfers", "domestic_remittances"
    ],
    "Digital Safety": ["con18", "con19", "con21", "con23"],
    "Financial Resilience": ["saved", "fin24a", "fin24b"],
}
FEATURES = [x for values in FEATURES_BY_DIMENSION.values() for x in values]

# These are common Findex special codes. This audit reports them separately;
# it does not assume every variable uses every code.
SPECIAL_CODES = {8, 9, 98, 99}

# Broad code-domain expectations based on the codebook variable definitions.
# Where an indicator has complex or constructed semantics, leave expected
# codes open and inspect the frequency table rather than guessing.
EXPECTED_CODES = {
    "con1": {1, 2, 3, 4},
    "con9": {1, 2, 8, 9},
    "con12": {1, 2, 3, 4, 7, 8, 9},
    "con18": {1, 2, 8, 9},
    "con19": {1, 2, 8, 9},
    "con21": {1, 2, 8, 9},
    "con23": {1, 2, 8, 9},
    "fin2": {1, 2, 3, 4},
    "account": {0, 1},
    "account_mob": {0, 1},
    "anydigpayment": {0, 1},
    "saved": {0, 1},
    "fin24a": {1, 2, 3, 4, 5, 6, 7, 8, 9},
    "fin24b": {1, 2, 3, 4, 5, 6, 7, 8, 9},
}
# internet_use and several constructed/complex indicators are intentionally
# left without a fixed code domain pending direct variable-definition review.


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not INPUT.exists():
        raise FileNotFoundError(f"Input dataset not found: {INPUT}")

    df = pd.read_csv(INPUT, low_memory=False)
    required = ["wpid_random", "economy"] + FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    rows = []
    frequency_rows = []
    economy_rows = []

    for dimension, variables in FEATURES_BY_DIMENSION.items():
        for feature in variables:
            s = pd.to_numeric(df[feature], errors="coerce")
            observed = s.notna()
            counts = s.value_counts(dropna=True).sort_index()

            expected = EXPECTED_CODES.get(feature)
            unexpected = []
            if expected is not None:
                unexpected = [
                    float(v) for v in counts.index
                    if float(v).is_integer() and int(v) not in expected
                ]

            special_count = int(s.isin(SPECIAL_CODES).sum())
            rows.append({
                "dimension": dimension,
                "feature": feature,
                "total_respondents": len(df),
                "observed_n": int(observed.sum()),
                "missing_n": int(s.isna().sum()),
                "observed_percent": round(observed.mean() * 100, 3),
                "distinct_numeric_codes": int(s.nunique(dropna=True)),
                "special_code_8_9_98_99_n": special_count,
                "special_code_percent_of_total": round(special_count / len(df) * 100, 3),
                "expected_domain_defined": expected is not None,
                "expected_codes": ",".join(map(str, sorted(expected))) if expected else "PENDING_DEFINITION_REVIEW",
                "unexpected_codes": ",".join(map(str, unexpected)),
                "unexpected_code_count": len(unexpected),
                "minimum_observed": float(s.min()) if observed.any() else None,
                "maximum_observed": float(s.max()) if observed.any() else None,
            })

            for code, n in counts.items():
                frequency_rows.append({
                    "dimension": dimension,
                    "feature": feature,
                    "observed_code": code,
                    "frequency": int(n),
                    "percent_of_all_respondents": round(n / len(df) * 100, 3),
                    "percent_of_observed_responses": round(n / observed.sum() * 100, 3)
                    if observed.sum() else 0,
                    "is_common_special_code": bool(code in SPECIAL_CODES),
                    "is_outside_defined_domain": (
                        bool(expected is not None and float(code).is_integer()
                             and int(code) not in expected)
                    ),
                })

            per_economy = df.groupby("economy")[feature].agg(
                total="size",
                observed="count"
            ).reset_index()
            per_economy["dimension"] = dimension
            per_economy["feature"] = feature
            per_economy["observed_percent"] = (
                per_economy["observed"] / per_economy["total"] * 100
            ).round(2)
            economy_rows.append(per_economy)

    feature_summary = pd.DataFrame(rows)
    code_frequency = pd.DataFrame(frequency_rows)
    economy_feature = pd.concat(economy_rows, ignore_index=True)

    # One economy summary row, including whether regionwb is available.
    econ_agg = df.groupby("economy").agg(
        original_respondents=("wpid_random", "nunique")
    ).reset_index()

    if "regionwb" in df.columns:
        region_map = (
            df[["economy", "regionwb"]]
            .dropna()
            .drop_duplicates("economy")
        )
        econ_agg = econ_agg.merge(region_map, on="economy", how="left")
    else:
        econ_agg["regionwb"] = "NOT_AVAILABLE_IN_STAGE2G"

    # Economy count of selected features with at least one observed response.
    econ_pivot = economy_feature.pivot_table(
        index="economy", columns="feature", values="observed",
        aggfunc="first", fill_value=0
    )
    econ_pivot["features_with_any_observed_response"] = (econ_pivot > 0).sum(axis=1)
    econ_pivot["features_with_50pct_or_more_observed"] = (
        economy_feature.assign(
            meets_50=economy_feature["observed_percent"] >= 50
        ).pivot_table(
            index="economy", columns="feature", values="meets_50",
            aggfunc="first", fill_value=False
        ).sum(axis=1)
    )
    economy_summary = econ_agg.merge(
        econ_pivot.reset_index(), on="economy", how="left"
    )

    # Region-level availability where regionwb exists.
    region_summary = None
    if "regionwb" in df.columns:
        region_summary = (
            df.groupby("regionwb")
            .agg(
                respondents=("wpid_random", "nunique"),
                economies=("economy", "nunique")
            )
            .reset_index()
        )

    paths = {
        "feature_summary": OUT / "160_feature_code_domain_summary.csv",
        "code_frequency": OUT / "161_feature_code_frequencies.csv",
        "economy_feature": OUT / "162_feature_availability_by_economy.csv",
        "economy_summary": OUT / "163_economy_feature_coverage_summary.csv",
        "region_summary": OUT / "164_region_coverage_summary.csv",
        "summary_json": OUT / "165_stage2o_k_run_summary.json",
        "report": OUT / "166_stage2o_k_run_report.md",
    }

    feature_summary.to_csv(paths["feature_summary"], index=False)
    code_frequency.to_csv(paths["code_frequency"], index=False)
    economy_feature.to_csv(paths["economy_feature"], index=False)
    economy_summary.to_csv(paths["economy_summary"], index=False)
    if region_summary is not None:
        region_summary.to_csv(paths["region_summary"], index=False)
    else:
        pd.DataFrame([{
            "status": "regionwb not present in Stage 2G dataset; use codebook economy mapping separately"
        }]).to_csv(paths["region_summary"], index=False)

    summary = {
        "stage": "2O-K",
        "respondents": int(len(df)),
        "economies": int(df["economy"].nunique()),
        "features_audited": len(FEATURES),
        "features_with_defined_expected_code_domain": int(
            feature_summary["expected_domain_defined"].sum()
        ),
        "features_with_unexpected_codes": int(
            (feature_summary["unexpected_code_count"] > 0).sum()
        ),
        "economies_with_regionwb": int(
            df.loc[df["regionwb"].notna(), "economy"].nunique()
        ) if "regionwb" in df.columns else 0,
        "regionwb_available": "regionwb" in df.columns,
        "recoding_performed": False,
        "imputation_performed": False,
        "scaling_performed": False,
        "respondents_removed": 0,
        "model_training_performed": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(paths["summary_json"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    report = [
        "# Stage 2O-K — Feature Code-Domain and Economy Coverage Audit",
        "",
        f"Generated: {summary['generated_at_utc']}",
        "",
        f"- Respondents: {len(df):,}",
        f"- Economies: {df['economy'].nunique():,}",
        f"- Features audited: {len(FEATURES)}",
        f"- Features with defined expected code domains: {summary['features_with_defined_expected_code_domain']}",
        f"- Features with unexpected codes: {summary['features_with_unexpected_codes']}",
        f"- World Bank regionwb available: {summary['regionwb_available']}",
        "",
        "## Feature summary",
        feature_summary.to_markdown(index=False),
        "",
        "## Safeguards",
        "- This is a diagnostic audit only.",
        "- No values were recoded or removed.",
        "- Special codes are reported, not automatically treated as missing.",
        "- Expected domains not explicitly specified in the script remain pending definition review.",
        "- The economy-level report must be reviewed before declaring the cohort globally comparable.",
        "",
        "## Output files",
    ] + [f"- `{p}`" for p in paths.values()]

    with open(paths["report"], "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")

    print("\nSTAGE 2O-K COMPLETED")
    print(json.dumps(summary, indent=2))
    print("\nFEATURE CODE-DOMAIN SUMMARY")
    print(feature_summary.to_string(index=False))
    print("\nECONOMY COVERAGE SUMMARY")
    print(economy_summary.head(10).to_string(index=False))
    print("\nOUTPUT FILES")
    for p in paths.values():
        print(p)


if __name__ == "__main__":
    main()
