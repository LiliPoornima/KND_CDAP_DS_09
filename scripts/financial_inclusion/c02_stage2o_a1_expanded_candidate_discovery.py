"""
Component 02 — Stage 2O-A1: Expanded Candidate Discovery with Stage 2M/2N Evidence Reuse

Purpose
-------
1. Reuse the existing Stage 2M/2N CSV outputs in:
   outputs/financial_inclusion/reports/05_conditional_feature_expansion
2. Read the existing 34-variable indicator selection register.
3. Build an expanded, provisional candidate inventory across the SAME five dimensions.
4. Calculate lightweight availability statistics only for newly discovered candidates.
5. Do NOT recode, impute, train models, approve indicators, or rerun Stage 2M/2N routing diagnostics.

Run from the repository root:
python scripts/financial_inclusion/c02_stage2o_a1_expanded_candidate_discovery.py

If your paths differ, pass --data, --register, --stage2-dir and --output-dir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATA = (
    PROJECT_ROOT
    / "data"
    / "financial_inclusion"
    / "raw"
    / "findex_microdata_2025_labelled_update112425.csv"
)
DEFAULT_REGISTER = (
    PROJECT_ROOT
    / "outputs"
    / "financial_inclusion"
    / "reports"
    / "01_data_preparation"
    / "fi_indicator_selection_register.csv"
)
DEFAULT_STAGE2_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "financial_inclusion"
    / "reports"
    / "05_conditional_feature_expansion"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "financial_inclusion"
    / "reports"
    / "06_expanded_candidate_discovery"
)

# Provisional candidate inventory. These are discovery candidates, not approved
# indicators. Existing register entries are also included automatically.
CANDIDATES = {
    "Connectivity": [
        "con1", "con2a", "con2b", "con2c", "con2d", "con2e", "con2f", "con2g",
        "con3", "con4", "con5", "con6", "con7", "con8", "con9", "con10",
        "con11", "con12", "con13", "con14", "con15", "con16", "con17",
        "internet_use", "con24", "con25", "con26", "con27", "con28", "con29",
        "con30", "con30a", "con30b", "con30c", "con30d", "con30e", "con30f",
        "con30g", "con30h", "con31", "con31a", "con31b", "con31c", "con31d",
        "con31e", "con31f", "con31g", "con31h", "con32",
    ],
    "Financial Access": [
        "account_fin", "account_mob", "account", "dig_account", "fin2",
        "fin4", "fin5", "fin6", "fin7", "fin8", "fin9", "fin10", "fin11",
        "fin11_1", "fin11_2", "fin12", "fin13a", "fin13b", "fin13c", "fin13d",
        "fin14", "fin15", "fin16", "fin17", "fin18", "fin19", "fin46",
        "fin48a", "fin48b", "fin48c", "fin48d", "fin48e", "fin49a", "fin49b",
        "fin49c", "fin49d", "fin49e", "fin49f",
    ],
    "Digital Financial Usage": [
        "anydigpayment", "merchantpay_dig", "pay_utilities",
        "domestic_remittances", "receive_wages", "receive_transfers",
        "receive_pensions", "receive_agriculture", "fin3", "fin20", "fin21",
        "fin25e1", "fin25e2", "fin25e3", "fin25e4", "fin26a", "fin26b",
        "fin27", "fh1", "fin28", "fh2", "fin29", "fh2a", "fin30", "fin31",
        "fin32", "fin33", "fin34a", "fin34b", "fin34c", "fin34d",
        "fin36", "fin37", "fin38", "fin39", "fin40", "fin41", "fin42",
        "fin43a", "fin43b", "fin43c", "fin43d",
    ],
    "Digital Safety": [
        "con18", "con19", "con20", "con21", "con22", "con23", "fin47", "fin48f",
    ],
    "Financial Resilience": [
        "saved", "borrowed", "fin22a", "fin22b", "fin22c", "fin22d",
        "fin22e", "fin22f", "fin22g", "fin22h", "fin23", "fin24", "fin24a",
        "fin24b", "fin24c", "fin24d1", "fin24d2", "fin24d3", "fin35",
        "fin44", "fin45", "fin50", "fin51",
    ],
}

STAGE2_FILES = [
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--register", type=Path, default=DEFAULT_REGISTER)
    parser.add_argument("--stage2-dir", type=Path, default=DEFAULT_STAGE2_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def normalise_variable_column(df: pd.DataFrame) -> str | None:
    likely = [
        "variable", "variable_name", "indicator", "indicator_variable",
        "candidate_variable", "feature", "column",
    ]
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for name in likely:
        if name in lower_map:
            return lower_map[name]
    return None


def load_existing_register(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Existing indicator register was not found: {path}"
        )
    df = pd.read_csv(path, low_memory=False)
    var_col = normalise_variable_column(df)
    if var_col is None:
        raise ValueError(
            "Could not identify the variable-name column in the register. "
            f"Available columns: {list(df.columns)}"
        )
    out = df.copy()
    out["_variable_key"] = out[var_col].astype(str).str.strip().str.lower()
    out["_register_variable_column"] = var_col
    return out


def load_stage2_evidence(stage2_dir: Path):
    evidence_rows = []
    missing_files = []
    for filename in STAGE2_FILES:
        path = stage2_dir / filename
        if not path.exists():
            missing_files.append(filename)
            continue
        try:
            df = pd.read_csv(path, low_memory=False)
            evidence_rows.append({
                "evidence_file": filename,
                "file_path": str(path),
                "exists": True,
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "column_names": " | ".join(map(str, df.columns)),
                "reuse_status": "Existing Stage 2M/2N evidence; not recalculated",
            })
        except Exception as exc:
            evidence_rows.append({
                "evidence_file": filename,
                "file_path": str(path),
                "exists": True,
                "rows": None,
                "columns": None,
                "column_names": "",
                "reuse_status": f"Read error: {exc}",
            })
    return pd.DataFrame(evidence_rows), missing_files


def main():
    args = parse_args()

    data_path = args.data.resolve()
    register_path = args.register.resolve()
    stage2_dir = args.stage2_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    for path, label in [
        (data_path, "Dataset"),
        (register_path, "Existing indicator register"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    if not stage2_dir.exists():
        raise FileNotFoundError(
            f"Stage 2M/2N report directory not found: {stage2_dir}"
        )

    print("[1/6] Reading dataset header only...")
    header = pd.read_csv(data_path, nrows=0, low_memory=False)
    dataset_columns = list(header.columns)
    dataset_lookup = {str(c).strip().lower(): c for c in dataset_columns}

    print("[2/6] Loading previous indicator register...")
    register = load_existing_register(register_path)
    register_vars = set(register["_variable_key"].dropna())

    print("[3/6] Reusing Stage 2M/2N evidence files...")
    evidence_index, missing_stage2 = load_stage2_evidence(stage2_dir)
    evidence_index.to_csv(
        output_dir / "60_stage2m_stage2n_evidence_index.csv", index=False
    )

    print("[4/6] Building expanded five-dimension candidate inventory...")
    records = []
    seen = set()

    for dimension, variables in CANDIDATES.items():
        for variable in variables:
            key = variable.strip().lower()
            if key in seen:
                continue
            seen.add(key)
            actual_name = dataset_lookup.get(key)
            if actual_name is None:
                continue
            records.append({
                "dimension": dimension,
                "variable": actual_name,
                "variable_key": key,
                "candidate_origin": (
                    "Existing 34-variable register"
                    if key in register_vars
                    else "New expanded discovery candidate"
                ),
                "in_previous_register": key in register_vars,
                "dataset_column_exists": True,
                "codebook_verified": False,
                "routing_verified": False,
                "selection_status": "Provisional — not approved",
                "stage2m_stage2n_reuse_note": (
                    "Use existing Stage 2M/2N evidence where applicable; "
                    "do not rerun those diagnostics in Stage 2O-A1."
                ),
            })

    # Include any existing register variables that are not in the curated list.
    register_var_to_dimension = {}
    for _, row in register.iterrows():
        key = row["_variable_key"]
        if key and key != "nan":
            for col in register.columns:
                if "dimension" in str(col).lower():
                    register_var_to_dimension[key] = str(row[col])
                    break

    for key in sorted(register_vars):
        if key in seen or key not in dataset_lookup:
            continue
        records.append({
            "dimension": register_var_to_dimension.get(key, "Needs dimension review"),
            "variable": dataset_lookup[key],
            "variable_key": key,
            "candidate_origin": "Existing 34-variable register",
            "in_previous_register": True,
            "dataset_column_exists": True,
            "codebook_verified": False,
            "routing_verified": False,
            "selection_status": "Provisional — not approved",
            "stage2m_stage2n_reuse_note": (
                "Existing register candidate; retain prior audit decisions."
            ),
        })

    inventory = pd.DataFrame(records)

    print("[5/6] Calculating lightweight availability only for NEW candidates...")
    new_variables = inventory.loc[
        ~inventory["in_previous_register"], "variable"
    ].tolist()

    # Load only newly discovered candidate columns plus a known economy identifier
    # if present. No recoding, imputation, routing test or model is performed.
    economy_candidates = [
        "economy", "economy_code", "economy_name", "country", "country_code",
        "economycode",
    ]
    economy_col = next(
        (dataset_lookup[k] for k in economy_candidates if k in dataset_lookup),
        None,
    )
    usecols = list(dict.fromkeys(new_variables + ([economy_col] if economy_col else [])))

    if usecols:
        data_new = pd.read_csv(
            data_path, usecols=usecols, low_memory=False
        )
        total_rows = len(data_new)
        availability = []
        for variable in new_variables:
            series = data_new[variable]
            nonmissing = int(series.notna().sum())
            missing = int(series.isna().sum())
            valid_economies = None
            if economy_col:
                valid_economies = int(
                    data_new.loc[series.notna(), economy_col].nunique(dropna=True)
                )
            availability.append({
                "variable": variable,
                "row_count": total_rows,
                "nonmissing_count": nonmissing,
                "missing_count": missing,
                "nonmissing_percent": round(
                    (nonmissing / total_rows * 100) if total_rows else 0, 3
                ),
                "economies_with_any_nonmissing": valid_economies,
                "diagnostic_scope": "Basic availability only; not codebook/routing validation",
            })
        availability_df = pd.DataFrame(availability)
    else:
        availability_df = pd.DataFrame(columns=[
            "variable", "row_count", "nonmissing_count", "missing_count",
            "nonmissing_percent", "economies_with_any_nonmissing",
            "diagnostic_scope",
        ])

    # Summary by dimension and origin.
    summary = (
        inventory.groupby(["dimension", "candidate_origin"], dropna=False)
        .agg(candidate_count=("variable", "nunique"))
        .reset_index()
    )
    dimension_summary = (
        inventory.groupby("dimension", dropna=False)
        .agg(
            total_candidates=("variable", "nunique"),
            existing_register_candidates=("in_previous_register", "sum"),
        )
        .reset_index()
    )
    dimension_summary["new_candidates"] = (
        dimension_summary["total_candidates"]
        - dimension_summary["existing_register_candidates"]
    )

    print("[6/6] Writing Stage 2O-A1 outputs...")
    inventory.to_csv(
        output_dir / "61_stage2o_a1_expanded_candidate_inventory.csv",
        index=False,
    )
    summary.to_csv(
        output_dir / "62_stage2o_a1_candidate_summary_by_dimension_origin.csv",
        index=False,
    )
    dimension_summary.to_csv(
        output_dir / "63_stage2o_a1_candidate_summary_by_dimension.csv",
        index=False,
    )
    availability_df.to_csv(
        output_dir / "64_stage2o_a1_new_candidate_availability.csv",
        index=False,
    )

    report_lines = [
        "# Stage 2O-A1 — Expanded Candidate Discovery",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Scope and safeguards",
        "- Existing five dimensions retained.",
        "- Existing 34-variable register retained as the baseline register.",
        "- Stage 2M/2N outputs indexed and reused; their routing diagnostics were not rerun.",
        "- Basic availability was calculated only for newly discovered candidates.",
        "- No recoding, imputation, model training or indicator approval was performed.",
        "- All new candidates remain provisional pending Stage 2O-B codebook/routing verification.",
        "",
        "## Input paths",
        f"- Dataset: `{data_path}`",
        f"- Existing register: `{register_path}`",
        f"- Stage 2M/2N evidence directory: `{stage2_dir}`",
        "",
        "## Stage 2M/2N evidence files",
        f"- Found: {len(evidence_index) - len(missing_stage2)} / {len(STAGE2_FILES)}",
        f"- Missing: {len(missing_stage2)}",
    ]
    if missing_stage2:
        report_lines.extend([f"  - `{name}`" for name in missing_stage2])

    report_lines.extend([
        "",
        "## Candidate totals",
        f"- Expanded candidates found in dataset: {len(inventory)}",
        f"- Existing-register candidates: {int(inventory['in_previous_register'].sum()) if len(inventory) else 0}",
        f"- New candidates: {int((~inventory['in_previous_register']).sum()) if len(inventory) else 0}",
        "",
        "## Dimension summary",
        dimension_summary.to_markdown(index=False) if len(dimension_summary) else "No candidates found.",
        "",
        "## Next step",
        "Proceed to Stage 2O-B: verify codebook meaning and conditional routing for NEW candidates only. "
        "Do not approve or recode a candidate from availability statistics alone.",
    ])
    (output_dir / "65_stage2o_a1_run_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    run_summary = {
        "stage": "2O-A1",
        "dataset": str(data_path),
        "dataset_column_count": len(dataset_columns),
        "register": str(register_path),
        "stage2_evidence_dir": str(stage2_dir),
        "stage2_evidence_files_expected": len(STAGE2_FILES),
        "stage2_evidence_files_found": len(STAGE2_FILES) - len(missing_stage2),
        "stage2_evidence_files_missing": missing_stage2,
        "expanded_candidate_count": int(len(inventory)),
        "existing_register_candidate_count": (
            int(inventory["in_previous_register"].sum()) if len(inventory) else 0
        ),
        "new_candidate_count": (
            int((~inventory["in_previous_register"]).sum()) if len(inventory) else 0
        ),
        "codebook_verified_count": 0,
        "routing_verified_count": 0,
        "approved_indicator_count": 0,
        "recoding_performed": False,
        "imputation_performed": False,
        "model_training_performed": False,
        "output_dir": str(output_dir),
    }
    (output_dir / "66_stage2o_a1_run_summary.json").write_text(
        json.dumps(run_summary, indent=2), encoding="utf-8"
    )

    print("\nStage 2O-A1 completed.")
    print(f"Candidates: {len(inventory)}")
    print(f"Existing register candidates: {int(inventory['in_previous_register'].sum()) if len(inventory) else 0}")
    print(f"New candidates: {int((~inventory['in_previous_register']).sum()) if len(inventory) else 0}")
    print(f"Stage 2M/2N evidence files found: {len(STAGE2_FILES) - len(missing_stage2)}/{len(STAGE2_FILES)}")
    print(f"Outputs: {output_dir}")


if __name__ == "__main__":
    main()
