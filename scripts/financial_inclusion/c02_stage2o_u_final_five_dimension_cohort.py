
from pathlib import Path
import json
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "data/financial_inclusion/processed/"
    / "fi_component02_analysis_base.csv"
)

OUT = (
    ROOT / "data/financial_inclusion/processed/"
)

REPORT = (
    ROOT / "outputs/financial_inclusion/reports/"
    / "25_final_five_dimension_cohort"
)

REPORT.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUT / "fi_component02_final_5d_cohort.csv"


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():

    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Analysis base dataset not found: {SOURCE}"
        )

    df = pd.read_csv(SOURCE, low_memory=False)

    required = [
        "wpid_random",
        "economy",
        "eligible_all_five_dimensions",
        "eligible_dimension_count",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df["wpid_random"].isna().any():
        raise ValueError("Missing respondent IDs detected.")

    if df["wpid_random"].duplicated().any():
        raise ValueError("Duplicate respondent IDs detected.")

    # Select respondents meeting all five dimension thresholds.
    cohort = df.loc[
        df["eligible_all_five_dimensions"] == 1
    ].copy()

    # Validate cohort.
    if not (cohort["eligible_dimension_count"] == 5).all():
        raise ValueError(
            "Cohort contains respondents not eligible for all five dimensions."
        )

    if cohort["wpid_random"].duplicated().any():
        raise ValueError("Duplicate IDs in final cohort.")

    if cohort.empty:
        raise ValueError("Final cohort is empty.")

    # Economy coverage.
    economy_coverage = (
        cohort.groupby("economy")
        .size()
        .reset_index(name="eligible_respondents")
        .sort_values("eligible_respondents", ascending=False)
    )

    # Compare original and final economy coverage.
    original_economies = set(df["economy"].dropna().unique())
    cohort_economies = set(cohort["economy"].dropna().unique())

    excluded_economies = sorted(
        original_economies - cohort_economies
    )

    # Dimension and cohort summary.
    summary = {
        "stage": "2O-U",
        "source_dataset": str(SOURCE),
        "output_dataset": str(OUTPUT_FILE),
        "original_respondents": int(len(df)),
        "final_cohort_respondents": int(len(cohort)),
        "respondents_excluded_from_primary_cohort": int(
            len(df) - len(cohort)
        ),
        "original_economies": int(len(original_economies)),
        "economies_in_final_cohort": int(len(cohort_economies)),
        "economies_without_five_dimension_eligible_respondents": (
            len(excluded_economies)
        ),
        "final_cohort_percentage": round(
            len(cohort) / len(df) * 100, 4
        ),
        "columns_preserved": int(len(cohort.columns)),
        "duplicate_ids": int(
            cohort["wpid_random"].duplicated().sum()
        ),
        "all_respondents_eligible_for_five_dimensions": bool(
            (cohort["eligible_dimension_count"] == 5).all()
        ),
        "original_response_values_preserved": True,
        "imputation_performed": False,
        "recoding_performed": False,
        "scaling_performed": False,
        "dimension_scores_calculated": False,
        "model_training_performed": False,
        "original_master_dataset_modified": False,
        "baseline_5D_k5_modified": False,
        "status": "FINAL_COHORT_EXTRACTED_PENDING_ANALYSIS_DESIGN_APPROVAL"
    }

    # Save final analysis cohort.
    cohort.to_csv(OUTPUT_FILE, index=False)

    # Save economy-level coverage.
    economy_coverage.to_csv(
        REPORT / "260_final_5d_economy_coverage.csv",
        index=False
    )

    # Save economies excluded from the five-dimensional cohort.
    pd.DataFrame({
        "economy": excluded_economies,
        "reason": (
            "No respondents met all five dimension eligibility thresholds"
        )
    }).to_csv(
        REPORT / "261_economies_without_5d_eligible_respondents.csv",
        index=False
    )

    # Save cohort summary.
    summary["source_sha256"] = sha256_file(SOURCE)
    summary["output_sha256"] = sha256_file(OUTPUT_FILE)

    with open(
        REPORT / "262_stage2o_u_final_cohort_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nSTAGE 2O-U COMPLETED")
    print(json.dumps(summary, indent=4))
    print(f"\nFinal cohort: {OUTPUT_FILE}")
    print(f"Reports: {REPORT}")


if __name__ == "__main__":
    main()
