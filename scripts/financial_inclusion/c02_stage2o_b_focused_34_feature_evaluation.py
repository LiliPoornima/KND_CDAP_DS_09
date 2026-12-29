"""
Component 02 — Stage 2O-B: Focused Evaluation of the Existing 34 Candidates

This script deliberately evaluates ONLY the 34 variables in the existing
fi_indicator_selection_register.csv. It does not scan all 199 columns for
new candidates.

It combines:
- Existing 34-variable register (meaning, dimension, codebook status,
  skip condition, prior priority and known issues)
- Raw-data availability and observed response-code frequencies for those 34
- Existing Stage 2M/2N reports, when present, as reusable routing evidence

It does NOT:
- add the 117 Stage 2O-A1 discovery candidates
- modify the baseline 5D_k5 feature set
- recode, impute, approve, or train models
- infer a conditional parent from missingness alone

Run from repository root:
python scripts/financial_inclusion/c02_stage2o_b_focused_34_feature_evaluation.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
DEFAULT_REGISTER = ROOT / "outputs/financial_inclusion/reports/01_data_preparation/fi_indicator_selection_register.csv"
DEFAULT_STAGE2_DIR = ROOT / "outputs/financial_inclusion/reports/05_conditional_feature_expansion"
DEFAULT_OUTPUT_DIR = ROOT / "outputs/financial_inclusion/reports/07_focused_34_feature_evaluation"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--register", type=Path, default=DEFAULT_REGISTER)
    p.add_argument("--stage2-dir", type=Path, default=DEFAULT_STAGE2_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return p.parse_args()


def first_existing(columns, names):
    lookup = {str(c).strip().lower(): c for c in columns}
    for n in names:
        if n.lower() in lookup:
            return lookup[n.lower()]
    return None


def read_stage2_evidence(stage2_dir: Path):
    files = [
        "40_codebook_routing_reconciliation.csv",
        "41_account_child_response_diagnostics.csv",
        "42_phone_child_response_diagnostics.csv",
        "43_fin24_response_diagnostics.csv",
        "44_routing_coverage_by_economy.csv",
        "45_fin26_account_universe_summary.csv",
        "46_account_constructed_union_comparison.csv",
        "47_fin26_response_by_account_status.csv",
        "48_fin26_outside_account_by_economy.csv",
        "49_phone_module_coverage_by_economy.csv",
        "50_phone_variable_availability_overlap.csv",
        "51_stage2n_overall_summary.csv",
    ]
    rows = []
    for name in files:
        p = stage2_dir / name
        rows.append({
            "evidence_file": name,
            "exists": p.exists(),
            "path": str(p),
            "reused_not_recomputed": True,
        })
    return pd.DataFrame(rows)


def safe_code_counts(series):
    counts = series.value_counts(dropna=True).head(15)
    return " | ".join(f"{str(k)}:{int(v)}" for k, v in counts.items())


def main():
    a = parse_args()
    for p, label in [(a.data, "Dataset"), (a.register, "34-feature register")]:
        if not p.exists():
            raise FileNotFoundError(f"{label} not found: {p}")

    a.output_dir.mkdir(parents=True, exist_ok=True)

    register = pd.read_csv(a.register, low_memory=False)
    required = {"variable", "dimension"}
    missing = required - set(register.columns)
    if missing:
        raise ValueError(f"Register is missing required columns: {sorted(missing)}")

    register["variable"] = register["variable"].astype(str).str.strip()
    variables = register["variable"].dropna().unique().tolist()

    # Only read the 34 registered feature columns plus economy identifier.
    header = pd.read_csv(a.data, nrows=0, low_memory=False)
    economy_col = first_existing(
        header.columns, ["economy", "economycode", "economy_code", "country"]
    )
    lookup = {str(c).strip().lower(): c for c in header.columns}
    missing_vars = [v for v in variables if v.lower() not in lookup]
    if missing_vars:
        raise ValueError(
            "The following registered candidates are not present in the dataset: "
            + ", ".join(missing_vars)
        )
    actual_vars = [lookup[v.lower()] for v in variables]
    usecols = actual_vars + ([economy_col] if economy_col else [])

    print(f"Loading only {len(actual_vars)} registered candidate variables...")
    data = pd.read_csv(a.data, usecols=list(dict.fromkeys(usecols)), low_memory=False)
    n = len(data)

    diagnostics = []
    for _, r in register.iterrows():
        var = lookup[r["variable"].lower()]
        s = data[var]
        nonmissing = int(s.notna().sum())
        missing_n = int(s.isna().sum())
        economies_available = None
        if economy_col:
            economies_available = int(data.loc[s.notna(), economy_col].nunique(dropna=True))

        diagnostics.append({
            "variable": var,
            "dimension": r.get("dimension", ""),
            "row_count": n,
            "nonmissing_count": nonmissing,
            "missing_count": missing_n,
            "nonmissing_percent": round(nonmissing / n * 100, 3) if n else 0,
            "missing_percent": round(missing_n / n * 100, 3) if n else 0,
            "economies_with_any_nonmissing": economies_available,
            "observed_top_codes": safe_code_counts(s),
        })

    diag = pd.DataFrame(diagnostics)
    combined = register.merge(diag, on=["variable", "dimension"], how="left")

    # Transparent flags for review only; these are not automatic keep/drop rules.
    def flag(row):
        flags = []
        if str(row.get("verification_status", "")).upper() != "VERIFIED":
            flags.append("Codebook issue or verification status needs attention")
        if pd.notna(row.get("missing_percent")) and row["missing_percent"] >= 80:
            flags.append("Very high overall missingness; check conditional universe")
        elif pd.notna(row.get("missing_percent")) and row["missing_percent"] >= 50:
            flags.append("High overall missingness; check routing and coverage")
        if str(row.get("skip_condition", "")).strip().lower() not in ("", "nan", "none"):
            flags.append("Conditional/constructed feature: eligible population must be documented")
        issue = str(row.get("issue", "")).strip()
        if issue and issue.lower() != "nan":
            flags.append("Existing issue recorded in register; carry forward")
        return "; ".join(dict.fromkeys(flags)) if flags else "No automatic review flag"

    combined["stage2o_review_flags"] = combined.apply(flag, axis=1)
    combined["stage2o_recommendation"] = "REVIEW — no automatic keep/drop"
    combined["conditional_feature_decision"] = "PENDING ELIGIBILITY AND COVERAGE REVIEW"
    combined["final_feature_decision"] = "PENDING"

    # Preserve Stage 2M/2N results by indexing the exact report files.
    evidence_index = read_stage2_evidence(a.stage2_dir)
    evidence_index.to_csv(
        a.output_dir / "80_stage2m_stage2n_reuse_index.csv", index=False
    )

    # Candidate summary only for the 34 registered features.
    summary = (
        combined.groupby("dimension", dropna=False)
        .agg(
            candidate_count=("variable", "nunique"),
            mean_nonmissing_percent=("nonmissing_percent", "mean"),
            median_nonmissing_percent=("nonmissing_percent", "median"),
            variables_with_50pct_or_more_missing=("missing_percent", lambda x: int((x >= 50).sum())),
            variables_with_80pct_or_more_missing=("missing_percent", lambda x: int((x >= 80).sum())),
        )
        .reset_index()
    )
    summary[["mean_nonmissing_percent", "median_nonmissing_percent"]] = (
        summary[["mean_nonmissing_percent", "median_nonmissing_percent"]].round(2)
    )

    combined.to_csv(
        a.output_dir / "81_stage2o_b_focused_34_candidate_evaluation.csv",
        index=False,
    )
    summary.to_csv(
        a.output_dir / "82_stage2o_b_dimension_summary.csv",
        index=False,
    )
    diag.to_csv(
        a.output_dir / "83_stage2o_b_34_candidate_data_diagnostics.csv",
        index=False,
    )

    report = [
        "# Stage 2O-B — Focused Evaluation of Existing 34 Candidates",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Scope",
        f"- Candidates evaluated: {len(variables)}",
        "- Candidate pool: existing fi_indicator_selection_register.csv only.",
        "- No new candidates were discovered or added.",
        "- Only the 34 registered feature columns were loaded from the raw dataset.",
        "- Existing Stage 2M/2N reports were indexed and reused, not rerun.",
        "- No recoding, imputation, model training, or final approval was performed.",
        "",
        "## Important review principles",
        "- High missingness must be interpreted against the documented question universe.",
        "- Conditional variables are not automatically excluded; assess eligible population, module/economy coverage and analytic usefulness.",
        "- Missing values must not be converted into 'No' without authoritative routing/coding evidence.",
        "- Do not infer parent eligibility from missingness alone.",
        "- Preserve unresolved con24 code 3/4 and fin26a/fin26b outside-account response issues.",
        "- Do not modify the 5D_k5 baseline feature set.",
        "",
        "## Summary by dimension",
        summary.to_markdown(index=False) if len(summary) else "No candidates found.",
        "",
        "## Stage 2M/2N evidence",
        f"- Existing evidence files found: {int(evidence_index['exists'].sum())}/{len(evidence_index)}",
        "",
        "## Next step",
        "Use the evaluation worksheet to perform conceptual relevance and redundancy review, "
        "then make documented keep / conditional-keep / hold / exclude decisions. "
        "Only after that should a small number of additional variables be considered, "
        "and only where a clearly identified measurement gap remains.",
    ]
    (a.output_dir / "84_stage2o_b_run_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )

    run = {
        "stage": "2O-B",
        "candidate_pool": "existing 34-variable register only",
        "candidate_count": len(variables),
        "dataset_rows_loaded": n,
        "feature_columns_loaded": len(actual_vars),
        "new_candidates_added": 0,
        "stage2m_stage2n_reports_found": int(evidence_index["exists"].sum()),
        "recoding_performed": False,
        "imputation_performed": False,
        "model_training_performed": False,
        "baseline_5D_k5_modified": False,
        "final_approvals_made": 0,
        "output_dir": str(a.output_dir.resolve()),
    }
    (a.output_dir / "85_stage2o_b_run_summary.json").write_text(
        json.dumps(run, indent=2), encoding="utf-8"
    )

    print("\nStage 2O-B completed.")
    print(f"Evaluated existing candidates: {len(variables)}")
    print(f"Stage 2M/2N evidence files found: {int(evidence_index['exists'].sum())}/12")
    print(f"Outputs: {a.output_dir.resolve()}")


if __name__ == "__main__":
    main()
