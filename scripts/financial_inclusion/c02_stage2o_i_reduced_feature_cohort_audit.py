"""
Stage 2O-I: Reduced feature and respondent cohort audit
Project: Component 02 - Global Digital Financial Inclusion

Purpose
-------
1. Use the validated Stage 2G dataset.
2. Retain a reduced 19-feature candidate set for assessment.
3. Quantify respondent coverage at feature and dimension levels.
4. Compare transparent dimension-coverage cohort thresholds.
5. Export separate all-respondent and dimension-specific datasets.
6. Do not recode, impute, scale, train models, or overwrite Stage 2G.

Important
---------
Missing values are not converted to No. The cohort is an audit output, not
a final approval of feature scoring. Conditional question universes remain
visible in the exported diagnostics.
"""

from pathlib import Path
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "financial_inclusion"
    / "processed"
    / "c02_analysis_dataset_stage2g.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "financial_inclusion"
    / "reports"
    / "14_reduced_feature_cohort_audit"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "financial_inclusion"
    / "processed"
)

# Reduced proposal: 19 candidates. This is an audit proposal, not yet
# a final dimension-scoring approval.
DIMENSION_FEATURES = {
    "Connectivity": [
        "con1", "internet_use", "con9", "con12"
    ],
    "Financial Access": [
        "account", "account_mob", "fin2"
    ],
    "Digital Financial Usage": [
        "anydigpayment", "pay_utilities", "receive_wages",
        "receive_transfers", "domestic_remittances"
    ],
    "Digital Safety": [
        "con18", "con19", "con21", "con23"
    ],
    "Financial Resilience": [
        "saved", "fin24a", "fin24b"
    ],
}

FEATURES = [
    feature
    for features in DIMENSION_FEATURES.values()
    for feature in features
]

# Minimum substantive feature counts for a dimension to be considered
# represented in the cohort. These are explicit audit thresholds.
DIMENSION_MINIMUMS = {
    "Connectivity": 2,
    "Financial Access": 2,
    "Digital Financial Usage": 3,
    "Digital Safety": 2,
    "Financial Resilience": 2,
}

# Common Findex special response codes. They are treated as non-substantive
# for coverage diagnostics only; original values are preserved in exports.
SPECIAL_NON_SUBSTANTIVE_CODES = {8, 9, 98, 99}

ID_CANDIDATES = ["wpid_random", "c02_row_id"]


def require_columns(df, columns, label):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"{label} is missing required columns: {missing}"
        )


def substantive_mask(series):
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.notna() & ~numeric.isin(SPECIAL_NON_SUBSTANTIVE_CODES)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Stage 2G input not found:\n{INPUT_FILE}\n"
            "Run c02_stage2o_g_master_dataset_validation.py first."
        )

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    require_columns(df, FEATURES, "Stage 2G dataset")
    require_columns(df, ["economy"], "Stage 2G dataset")

    id_col = next((c for c in ID_CANDIDATES if c in df.columns), None)
    if id_col is None:
        raise ValueError(
            "Neither wpid_random nor c02_row_id was found. "
            "A stable respondent identifier is required."
        )

    # Preserve all source rows and original feature values.
    keep_cols = [id_col, "economy"]
    for optional in ["economycode", "wgt", "year"]:
        if optional in df.columns and optional not in keep_cols:
            keep_cols.append(optional)
    keep_cols += FEATURES

    selected = df[keep_cols].copy()

    # Feature-level availability diagnostics.
    feature_rows = []
    substantive = pd.DataFrame(index=df.index)

    for dimension, variables in DIMENSION_FEATURES.items():
        for variable in variables:
            observed = df[variable].notna()
            valid = substantive_mask(df[variable])
            substantive[variable] = valid

            feature_rows.append({
                "dimension": dimension,
                "feature": variable,
                "respondents_total": len(df),
                "observed_n": int(observed.sum()),
                "observed_percent": round(observed.mean() * 100, 3),
                "substantive_n": int(valid.sum()),
                "substantive_percent": round(valid.mean() * 100, 3),
                "special_or_non_substantive_n": int(
                    (observed & ~valid).sum()
                ),
                "economies_with_observed_values": int(
                    df.loc[observed, "economy"].nunique()
                ),
                "economies_with_substantive_values": int(
                    df.loc[valid, "economy"].nunique()
                ),
            })

    feature_coverage = pd.DataFrame(feature_rows)

    # Dimension-level respondent coverage.
    dimension_counts = pd.DataFrame(index=df.index)
    dimension_flags = pd.DataFrame(index=df.index)
    dimension_rows = []

    for dimension, variables in DIMENSION_FEATURES.items():
        count = substantive[variables].sum(axis=1)
        minimum = DIMENSION_MINIMUMS[dimension]
        flag = count >= minimum

        dimension_counts[dimension] = count
        dimension_flags[dimension] = flag

        dimension_rows.append({
            "dimension": dimension,
            "feature_count": len(variables),
            "minimum_substantive_features_required": minimum,
            "respondents_with_at_least_one_substantive_feature": int(
                (count >= 1).sum()
            ),
            "respondents_meeting_dimension_minimum": int(flag.sum()),
            "percent_meeting_dimension_minimum": round(
                flag.mean() * 100, 3
            ),
        })

    dimension_coverage = pd.DataFrame(dimension_rows)

    # Evaluate common cohorts requiring different numbers of represented
    # dimensions. No row is deleted from the all-respondent dataset.
    cohort_rows = []
    cohort_masks = {}

    for required_dimensions in range(1, len(DIMENSION_FEATURES) + 1):
        mask = dimension_flags.sum(axis=1) >= required_dimensions
        cohort_masks[required_dimensions] = mask
        cohort_rows.append({
            "cohort_rule": (
                f"At least {required_dimensions} of "
                f"{len(DIMENSION_FEATURES)} dimensions meet minimum"
            ),
            "required_dimensions": required_dimensions,
            "respondent_count": int(mask.sum()),
            "percent_of_full_dataset": round(mask.mean() * 100, 3),
            "excluded_from_full_dataset": int((~mask).sum()),
            "economy_count": int(df.loc[mask, "economy"].nunique()),
        })

    cohort_comparison = pd.DataFrame(cohort_rows)

    # Strict all-5-dimension cohort is the provisional common cohort.
    # It is not automatically the final clustering cohort.
    main_mask = cohort_masks[len(DIMENSION_FEATURES)]

    # Separate dimension-specific cohorts.
    dimension_cohort_frames = []
    for dimension in DIMENSION_FEATURES:
        mask = dimension_flags[dimension]
        part = selected.loc[mask].copy()
        part.insert(2, "cohort_dimension", dimension)
        part.insert(
            3,
            "substantive_feature_count_in_dimension",
            dimension_counts.loc[mask, dimension].astype(int).values,
        )
        dimension_cohort_frames.append(part)

    dimension_specific = pd.concat(
        dimension_cohort_frames,
        ignore_index=True
    )

    # Add per-dimension feature counts and flags to an audit-only cohort
    # file, keeping all rows for transparent review.
    cohort_audit = selected[[id_col, "economy"]].copy()
    for dimension in DIMENSION_FEATURES:
        cohort_audit[f"{dimension}_substantive_count"] = (
            dimension_counts[dimension].astype(int)
        )
        cohort_audit[f"{dimension}_meets_minimum"] = (
            dimension_flags[dimension].astype(bool)
        )
    cohort_audit["dimensions_meeting_minimum"] = (
        dimension_flags.sum(axis=1).astype(int)
    )
    cohort_audit["meets_all_five_dimension_minimums"] = main_mask.astype(bool)

    # Export files.
    paths = {
        "selected_all_respondents": (
            PROCESSED_DIR / "c02_selected_features_all_respondents.csv"
        ),
        "dimension_specific_cohorts": (
            PROCESSED_DIR / "c02_dimension_specific_cohorts.csv"
        ),
        "provisional_all_five_dimension_cohort": (
            PROCESSED_DIR / "c02_provisional_all_five_dimension_cohort.csv"
        ),
        "feature_coverage": OUTPUT_DIR / "140_feature_coverage.csv",
        "dimension_coverage": OUTPUT_DIR / "141_dimension_coverage.csv",
        "cohort_comparison": OUTPUT_DIR / "142_cohort_threshold_comparison.csv",
        "respondent_cohort_audit": OUTPUT_DIR / "143_respondent_cohort_audit.csv",
        "run_summary": OUTPUT_DIR / "144_stage2o_i_run_summary.json",
        "run_report": OUTPUT_DIR / "145_stage2o_i_run_report.md",
    }

    selected.to_csv(paths["selected_all_respondents"], index=False)
    dimension_specific.to_csv(
        paths["dimension_specific_cohorts"], index=False
    )
    selected.loc[main_mask].to_csv(
        paths["provisional_all_five_dimension_cohort"], index=False
    )
    feature_coverage.to_csv(paths["feature_coverage"], index=False)
    dimension_coverage.to_csv(paths["dimension_coverage"], index=False)
    cohort_comparison.to_csv(paths["cohort_comparison"], index=False)
    cohort_audit.to_csv(paths["respondent_cohort_audit"], index=False)

    summary = {
        "stage": "2O-I",
        "input_file": str(INPUT_FILE),
        "respondents_original": int(len(df)),
        "economies_original": int(df["economy"].nunique()),
        "selected_feature_count": int(len(FEATURES)),
        "selected_features_by_dimension": DIMENSION_FEATURES,
        "dimension_minimums": DIMENSION_MINIMUMS,
        "provisional_all_five_dimension_cohort_n": int(main_mask.sum()),
        "provisional_all_five_dimension_cohort_percent": round(
            main_mask.mean() * 100, 3
        ),
        "provisional_all_five_dimension_cohort_economies": int(
            df.loc[main_mask, "economy"].nunique()
        ),
        "cohort_threshold_counts": {
            str(k): int(v.sum()) for k, v in cohort_masks.items()
        },
        "recoding_performed": False,
        "imputation_performed": False,
        "scaling_performed": False,
        "model_training_performed": False,
        "raw_or_stage2g_modified": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    with open(paths["run_summary"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    report = [
        "# Stage 2O-I — Reduced Feature and Respondent Cohort Audit",
        "",
        f"Generated: {summary['generated_at_utc']}",
        "",
        "## Dataset",
        f"- Input respondents: {len(df):,}",
        f"- Economies: {df['economy'].nunique():,}",
        f"- Reduced candidate features: {len(FEATURES)}",
        "",
        "## Dimension minimums",
        "| Dimension | Features | Minimum substantive features |",
        "|---|---:|---:|",
    ]
    for dim, variables in DIMENSION_FEATURES.items():
        report.append(
            f"| {dim} | {len(variables)} | {DIMENSION_MINIMUMS[dim]} |"
        )

    report += [
        "",
        "## Cohort threshold comparison",
        cohort_comparison.to_markdown(index=False),
        "",
        "## Dimension coverage",
        dimension_coverage.to_markdown(index=False),
        "",
        "## Safeguards",
        "- Original Stage 2G data was not overwritten.",
        "- No recoding, imputation, scaling, or model training was performed.",
        "- Missing values were not converted to No.",
        "- The all-five-dimension cohort is provisional, not an automatic final sample.",
        "- Dimension-specific cohorts are exported separately.",
        "- Special codes 8, 9, 98 and 99 are excluded from substantive coverage counts only; original values are preserved.",
        "",
        "## Output files",
    ]
    for key, path in paths.items():
        report.append(f"- `{path}`")

    with open(paths["run_report"], "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")

    print("\nSTAGE 2O-I COMPLETED")
    print(json.dumps(summary, indent=2))
    print("\nDIMENSION COVERAGE")
    print(dimension_coverage.to_string(index=False))
    print("\nCOHORT THRESHOLD COMPARISON")
    print(cohort_comparison.to_string(index=False))
    print("\nOUTPUT FILES")
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
