
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "data/financial_inclusion/raw/"
    / "findex_microdata_2025_labelled_update112425.csv"
)

OUT = (
    ROOT / "outputs/financial_inclusion/reports/"
    / "23_financial_resilience_routing_audit"
)
OUT.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_csv(
        SOURCE,
        usecols=["wpid_random", "economy", "fin24", "fin24a", "fin24b"],
        low_memory=False
    )

    # Codebook: fin24a is asked only for fin24 codes 1–6.
    fin24a_expected = df["fin24"].isin([1, 2, 3, 4, 5, 6])

    # fin24b is not restricted to fin24 codes 1–6.
    fin24b_expected = df["fin24"].isin(
        [1, 2, 3, 4, 5, 6, 7, 8, 9]
    )

    fin24a_observed = df["fin24a"].notna()
    fin24b_observed = df["fin24b"].notna()

    # Routing diagnostics
    routing = pd.DataFrame([
        {
            "variable": "fin24a",
            "expected_universe": "fin24 codes 1-6",
            "expected_eligible": int(fin24a_expected.sum()),
            "observed": int(fin24a_observed.sum()),
            "observed_within_expected_universe": int(
                (fin24a_expected & fin24a_observed).sum()
            ),
            "missing_within_expected_universe": int(
                (fin24a_expected & ~fin24a_observed).sum()
            ),
            "observed_outside_expected_universe": int(
                (~fin24a_expected & fin24a_observed).sum()
            ),
        },
        {
            "variable": "fin24b",
            "expected_universe": "fin24 codes 1-9",
            "expected_eligible": int(fin24b_expected.sum()),
            "observed": int(fin24b_observed.sum()),
            "observed_within_expected_universe": int(
                (fin24b_expected & fin24b_observed).sum()
            ),
            "missing_within_expected_universe": int(
                (fin24b_expected & ~fin24b_observed).sum()
            ),
            "observed_outside_expected_universe": int(
                (~fin24b_expected & fin24b_observed).sum()
            ),
        }
    ])

    # Cross-tabulations preserve the original response codes.
    fin24a_cross = pd.crosstab(
        df["fin24"],
        df["fin24a"],
        dropna=False
    )

    fin24b_cross = pd.crosstab(
        df["fin24"],
        df["fin24b"],
        dropna=False
    )

    # Code-level response distribution.
    code_rows = []

    for variable in ["fin24", "fin24a", "fin24b"]:
        counts = df[variable].value_counts(
            dropna=False
        ).sort_index()

        for code, count in counts.items():
            code_rows.append({
                "variable": variable,
                "code": "MISSING" if pd.isna(code) else int(code),
                "count": int(count)
            })

    code_frequency = pd.DataFrame(code_rows)

    # Economy-level coverage.
    economy_rows = []

    for economy, group in df.groupby("economy"):
        economy_rows.append({
            "economy": economy,
            "respondents": len(group),
            "fin24_observed": int(group["fin24"].notna().sum()),
            "fin24a_observed": int(group["fin24a"].notna().sum()),
            "fin24b_observed": int(group["fin24b"].notna().sum()),
            "fin24a_expected_eligible": int(
                group["fin24"].isin([1, 2, 3, 4, 5, 6]).sum()
            ),
            "fin24b_expected_eligible": int(
                group["fin24"].isin(
                    [1, 2, 3, 4, 5, 6, 7, 8, 9]
                ).sum()
            ),
        })

    economy_coverage = pd.DataFrame(economy_rows)

    summary = {
        "stage": "2O-S",
        "respondents": int(len(df)),
        "economies": int(df["economy"].nunique()),
        "fin24a_expected_eligible": int(fin24a_expected.sum()),
        "fin24a_observed": int(fin24a_observed.sum()),
        "fin24a_missing_within_expected_universe": int(
            (fin24a_expected & ~fin24a_observed).sum()
        ),
        "fin24a_observed_outside_expected_universe": int(
            (~fin24a_expected & fin24a_observed).sum()
        ),
        "fin24b_expected_eligible": int(fin24b_expected.sum()),
        "fin24b_observed": int(fin24b_observed.sum()),
        "fin24b_missing_within_expected_universe": int(
            (fin24b_expected & ~fin24b_observed).sum()
        ),
        "fin24b_observed_outside_expected_universe": int(
            (~fin24b_expected & fin24b_observed).sum()
        ),
        "raw_data_modified": False,
        "recoding_performed": False,
        "imputation_performed": False,
        "scoring_performed": False,
        "model_training_performed": False,
        "cohort_frozen": False,
        "approval_status": "PENDING_REVIEW"
    }

    routing.to_csv(
        OUT / "240_financial_resilience_routing_summary.csv",
        index=False
    )
    fin24a_cross.to_csv(
        OUT / "241_fin24_fin24a_crosstab.csv"
    )
    fin24b_cross.to_csv(
        OUT / "242_fin24_fin24b_crosstab.csv"
    )
    code_frequency.to_csv(
        OUT / "243_financial_resilience_code_frequency.csv",
        index=False
    )
    economy_coverage.to_csv(
        OUT / "244_financial_resilience_economy_coverage.csv",
        index=False
    )

    with open(
        OUT / "245_stage2o_s_run_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\nSTAGE 2O-S COMPLETED")
    print(json.dumps(summary, indent=4))
    print(f"\nOutputs saved to: {OUT}")


if __name__ == "__main__":
    main()
