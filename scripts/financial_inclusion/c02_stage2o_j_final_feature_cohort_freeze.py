"""
Stage 2O-J: Final feature and respondent cohort freeze (provisional)

Creates:
1. Main four-dimension cohort: all four non-safety dimensions meet
   their minimum substantive-feature requirements.
2. Five-dimension subset: all five dimensions meet their requirements.
3. Digital Safety eligible cohort: Digital Safety meets its minimum.
4. Economy-level coverage and respondent exclusion diagnostics.
5. A frozen candidate feature register, distinguishing main and safety-only
   features.

No recoding, imputation, scaling, weighting, model training, or baseline
modification is performed. This is a cohort/feature freeze candidate;
review the outputs before treating it as final.
"""

from pathlib import Path
import json
from datetime import datetime, timezone

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT / "outputs" / "financial_inclusion" / "processed"
    / "c02_analysis_dataset_stage2g.csv"
)
AUDIT_FILE = (
    PROJECT_ROOT / "outputs" / "financial_inclusion" / "reports"
    / "14_reduced_feature_cohort_audit" / "143_respondent_cohort_audit.csv"
)
OUT_DIR = (
    PROJECT_ROOT / "outputs" / "financial_inclusion" / "reports"
    / "15_final_cohort_freeze"
)
PROCESSED_DIR = (
    PROJECT_ROOT / "outputs" / "financial_inclusion" / "processed"
)

DIMENSIONS = {
    "Connectivity": ["con1", "internet_use", "con9", "con12"],
    "Financial Access": ["account", "account_mob", "fin2"],
    "Digital Financial Usage": [
        "anydigpayment", "pay_utilities", "receive_wages",
        "receive_transfers", "domestic_remittances"
    ],
    "Digital Safety": ["con18", "con19", "con21", "con23"],
    "Financial Resilience": ["saved", "fin24a", "fin24b"],
}
MINIMUMS = {
    "Connectivity": 2,
    "Financial Access": 2,
    "Digital Financial Usage": 3,
    "Digital Safety": 2,
    "Financial Resilience": 2,
}
MAIN_DIMS = [
    "Connectivity", "Financial Access",
    "Digital Financial Usage", "Financial Resilience"
]
SAFETY_DIM = "Digital Safety"
ALL_FEATURES = [v for values in DIMENSIONS.values() for v in values]
MAIN_FEATURES = [v for d in MAIN_DIMS for v in DIMENSIONS[d]]
SAFETY_FEATURES = DIMENSIONS[SAFETY_DIM]


def check_columns(frame, columns, label):
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Stage 2G dataset not found: {DATA_FILE}")
    if not AUDIT_FILE.exists():
        raise FileNotFoundError(f"Stage 2O-I respondent audit not found: {AUDIT_FILE}")

    data = pd.read_csv(DATA_FILE, low_memory=False)
    audit = pd.read_csv(AUDIT_FILE, low_memory=False)

    check_columns(data, ["wpid_random", "economy"] + ALL_FEATURES, "Stage 2G dataset")
    check_columns(
        audit,
        ["wpid_random", "economy"] +
        [f"{d}_meets_minimum" for d in DIMENSIONS],
        "Stage 2O-I respondent audit"
    )

    if data["wpid_random"].duplicated().any():
        raise ValueError("Duplicate wpid_random values in Stage 2G dataset.")
    if audit["wpid_random"].duplicated().any():
        raise ValueError("Duplicate wpid_random values in respondent audit.")

    # Align audit records to Stage 2G IDs; do not silently accept mismatches.
    merged = data[["wpid_random", "economy"]].merge(
        audit,
        on="wpid_random",
        how="left",
        suffixes=("_data", "_audit"),
        validate="one_to_one",
        indicator=True
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError("Some Stage 2G respondents are missing from the Stage 2O-I audit.")

    economy_a = merged["economy_data"].astype(str)
    economy_b = merged["economy_audit"].astype(str)
    if not economy_a.equals(economy_b):
        raise ValueError("Economy values differ between Stage 2G and Stage 2O-I audit.")

    flag_cols = {d: f"{d}_meets_minimum" for d in DIMENSIONS}
    for d, col in flag_cols.items():
        merged[col] = merged[col].astype(str).str.lower().map(
            {"true": True, "false": False, "1": True, "0": False}
        )
        if merged[col].isna().any():
            raise ValueError(f"Invalid or missing dimension flag: {col}")

    main_mask = merged[[flag_cols[d] for d in MAIN_DIMS]].all(axis=1)
    safety_mask = merged[flag_cols[SAFETY_DIM]]
    five_dim_mask = main_mask & safety_mask

    # Confirm the expected cohort relationships from the audit.
    if int(main_mask.sum()) != 91901:
        raise ValueError(
            f"Expected 91,901 four-dimension respondents, got {int(main_mask.sum())}. "
            "Review Stage 2O-I audit before proceeding."
        )
    if int(five_dim_mask.sum()) != 64606:
        raise ValueError(
            f"Expected 64,606 five-dimension respondents, got {int(five_dim_mask.sum())}. "
            "Review Stage 2O-I audit before proceeding."
        )

    # Dataset columns: ID, economy, optional design/context columns, features.
    optional = [c for c in ["wgt", "economycode", "region"] if c in data.columns]
    cols = ["wpid_random", "economy"] + optional + ALL_FEATURES
    selected = data[cols].copy()

    main_data = selected.loc[main_mask.values, ["wpid_random", "economy"] + optional + MAIN_FEATURES].copy()
    five_data = selected.loc[five_dim_mask.values, ["wpid_random", "economy"] + optional + ALL_FEATURES].copy()
    safety_data = selected.loc[safety_mask.values, ["wpid_random", "economy"] + optional + ALL_FEATURES].copy()

    # Add cohort membership flags to a respondent-level audit, not feature data.
    respondent_audit = merged[
        ["wpid_random", "economy_data"] +
        [flag_cols[d] for d in DIMENSIONS]
    ].copy()
    respondent_audit = respondent_audit.rename(columns={"economy_data": "economy"})
    respondent_audit["main_four_dimension_cohort"] = main_mask.values
    respondent_audit["digital_safety_eligible_cohort"] = safety_mask.values
    respondent_audit["five_dimension_intersection"] = five_dim_mask.values
    respondent_audit["exclusion_reason_from_main_cohort"] = ""
    respondent_audit.loc[
        ~main_mask.values,
        "exclusion_reason_from_main_cohort"
    ] = "Does not meet minimum in one or more of the four non-safety dimensions"
    respondent_audit["exclusion_reason_from_five_dimension_cohort"] = ""
    respondent_audit.loc[
        ~five_dim_mask.values & main_mask.values,
        "exclusion_reason_from_five_dimension_cohort"
    ] = "Does not meet Digital Safety minimum"
    respondent_audit.loc[
        ~main_mask.values,
        "exclusion_reason_from_five_dimension_cohort"
    ] = "Does not meet minimum in one or more of the four non-safety dimensions"

    # Economy-level population and coverage.
    base_econ = data.groupby("economy")["wpid_random"].nunique().rename("original_respondents")
    main_econ = main_data.groupby("economy")["wpid_random"].nunique().rename("main_four_dimension_n")
    safety_econ = safety_data.groupby("economy")["wpid_random"].nunique().rename("digital_safety_cohort_n")
    five_econ = five_data.groupby("economy")["wpid_random"].nunique().rename("five_dimension_n")

    economy = pd.concat([base_econ, main_econ, safety_econ, five_econ], axis=1).fillna(0)
    for col in ["main_four_dimension_n", "digital_safety_cohort_n", "five_dimension_n"]:
        economy[col] = economy[col].astype(int)
    economy["main_four_dimension_retention_percent"] = (
        economy["main_four_dimension_n"] / economy["original_respondents"] * 100
    ).round(2)
    economy["digital_safety_retention_percent"] = (
        economy["digital_safety_cohort_n"] / economy["original_respondents"] * 100
    ).round(2)
    economy["five_dimension_retention_percent"] = (
        economy["five_dimension_n"] / economy["original_respondents"] * 100
    ).round(2)
    economy["included_in_main_cohort"] = economy["main_four_dimension_n"] > 0
    economy["included_in_safety_cohort"] = economy["digital_safety_cohort_n"] > 0
    economy["included_in_five_dimension_cohort"] = economy["five_dimension_n"] > 0
    economy = economy.reset_index()

    # Feature register clearly separates primary four-dimension features
    # from Digital Safety features that are analysed in the safety cohort.
    register_rows = []
    for d, features in DIMENSIONS.items():
        for f in features:
            register_rows.append({
                "dimension": d,
                "feature": f,
                "role": "MAIN_ANALYSIS_CANDIDATE" if d in MAIN_DIMS else "DIGITAL_SAFETY_COHORT_CANDIDATE",
                "included_in_main_four_dimension_dataset": d in MAIN_DIMS,
                "included_in_five_dimension_dataset": True,
                "scoring_approved": False,
                "note": (
                    "Candidate only; requires code-domain, direction and redundancy review."
                )
            })
    feature_register = pd.DataFrame(register_rows)

    # Summary and files.
    files = {
        "main_dataset": PROCESSED_DIR / "c02_main_four_dimension_cohort_stage2j.csv",
        "safety_dataset": PROCESSED_DIR / "c02_digital_safety_cohort_stage2j.csv",
        "five_dimension_dataset": PROCESSED_DIR / "c02_five_dimension_intersection_stage2j.csv",
        "feature_register": OUT_DIR / "150_stage2j_feature_register.csv",
        "economy_coverage": OUT_DIR / "151_stage2j_economy_coverage.csv",
        "respondent_audit": OUT_DIR / "152_stage2j_respondent_cohort_audit.csv",
        "cohort_summary": OUT_DIR / "153_stage2j_cohort_summary.csv",
        "summary_json": OUT_DIR / "154_stage2j_run_summary.json",
        "report": OUT_DIR / "155_stage2j_run_report.md",
    }

    main_data.to_csv(files["main_dataset"], index=False)
    safety_data.to_csv(files["safety_dataset"], index=False)
    five_data.to_csv(files["five_dimension_dataset"], index=False)
    feature_register.to_csv(files["feature_register"], index=False)
    economy.to_csv(files["economy_coverage"], index=False)
    respondent_audit.to_csv(files["respondent_audit"], index=False)

    summary_table = pd.DataFrame([
        {
            "cohort": "Main four non-safety dimensions",
            "respondents": len(main_data),
            "economies": main_data["economy"].nunique(),
            "features_in_export": len(MAIN_FEATURES),
            "retention_percent": round(len(main_data) / len(data) * 100, 3),
            "definition": "All four non-safety dimension minimums met"
        },
        {
            "cohort": "Digital Safety eligible population",
            "respondents": len(safety_data),
            "economies": safety_data["economy"].nunique(),
            "features_in_export": len(ALL_FEATURES),
            "retention_percent": round(len(safety_data) / len(data) * 100, 3),
            "definition": "Digital Safety minimum met; other dimensions retained as context"
        },
        {
            "cohort": "Five-dimension intersection",
            "respondents": len(five_data),
            "economies": five_data["economy"].nunique(),
            "features_in_export": len(ALL_FEATURES),
            "retention_percent": round(len(five_data) / len(data) * 100, 3),
            "definition": "All five dimension minimums met"
        },
    ])
    summary_table.to_csv(files["cohort_summary"], index=False)

    summary = {
        "stage": "2O-J",
        "source_dataset": str(DATA_FILE),
        "source_audit": str(AUDIT_FILE),
        "original_respondents": int(len(data)),
        "original_economies": int(data["economy"].nunique()),
        "candidate_feature_count": len(ALL_FEATURES),
        "main_four_dimension_features": MAIN_FEATURES,
        "digital_safety_features": SAFETY_FEATURES,
        "main_four_dimension_cohort": {
            "respondents": int(len(main_data)),
            "economies": int(main_data["economy"].nunique()),
            "retention_percent": round(len(main_data) / len(data) * 100, 3),
        },
        "digital_safety_eligible_cohort": {
            "respondents": int(len(safety_data)),
            "economies": int(safety_data["economy"].nunique()),
            "retention_percent": round(len(safety_data) / len(data) * 100, 3),
        },
        "five_dimension_intersection": {
            "respondents": int(len(five_data)),
            "economies": int(five_data["economy"].nunique()),
            "retention_percent": round(len(five_data) / len(data) * 100, 3),
        },
        "feature_scoring_approved": False,
        "recoding_performed": False,
        "imputation_performed": False,
        "scaling_performed": False,
        "model_training_performed": False,
        "baseline_5D_k5_modified": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(files["summary_json"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    report = [
        "# Stage 2O-J — Final Feature and Cohort Freeze Candidate",
        "",
        f"Generated: {summary['generated_at_utc']}",
        "",
        "## Cohort summary",
        summary_table.to_markdown(index=False),
        "",
        "## Main four-dimension features",
        ", ".join(MAIN_FEATURES),
        "",
        "## Digital Safety features",
        ", ".join(SAFETY_FEATURES),
        "",
        "## Interpretation",
        "- The main cohort requires all four non-safety dimensions to meet their minimum feature counts.",
        "- Digital Safety is analysed in its own eligible population.",
        "- The five-dimension dataset is the intersection of the main cohort and Digital Safety cohort.",
        "- Economy-level coverage is exported to assess geographic representation.",
        "- Features remain candidates; this script does not approve scoring or clustering.",
        "- No missing values were converted to No, and no rows were removed from the source dataset.",
        "",
        "## Safeguards",
        "- Stage 2G source data was not modified.",
        "- No recoding, imputation, scaling, or model training was performed.",
        "- The existing 5D_k5 baseline was not modified.",
        "",
        "## Output files",
    ]
    report.extend(f"- `{p}`" for p in files.values())
    with open(files["report"], "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")

    print("\nSTAGE 2O-J COMPLETED")
    print(json.dumps(summary, indent=2))
    print("\nCOHORT SUMMARY")
    print(summary_table.to_string(index=False))
    print("\nECONOMY COVERAGE PREVIEW")
    print(economy.sort_values("main_four_dimension_n").head(10).to_string(index=False))
    print("\nOUTPUT FILES")
    for p in files.values():
        print(p)


if __name__ == "__main__":
    main()
