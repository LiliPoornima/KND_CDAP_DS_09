"""Stage 2O-A: Expanded candidate feature discovery for Component 02.

Purpose
-------
Create a broad, auditable inventory of candidate variables across the existing
five dimensions. This is a discovery/diagnostic stage only: it does NOT approve
features, recode values, impute missing data, fit models, or modify the source CSV.

Run from the repository root:
    python scripts/financial_inclusion/c02_stage2o_a_expanded_candidate_discovery.py

Expected input:
    data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv

If your raw CSV is stored elsewhere, set DATA_PATH below or use --data.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


# ---------------------------------------------------------------------------
# 1. Project paths and discovery configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = (
    PROJECT_ROOT / "data" / "financial_inclusion" / "raw"
    / "findex_microdata_2025_labelled_update112425.csv"
)
DEFAULT_REGISTER_PATH = (
    PROJECT_ROOT / "data" / "financial_inclusion" / "processed"
    / "fi_indicator_selection_register.csv"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "financial_inclusion" / "reports"
    / "06_expanded_candidate_discovery"
)

DIMENSIONS = [
    "Connectivity",
    "Financial Access",
    "Digital Financial Usage",
    "Digital Safety",
    "Financial Resilience",
]

# Broad candidate groups. These are proposed mappings for human review, not
# final decisions. Some variables are deliberately marked REVIEW_DIMENSION.
CANDIDATE_GROUPS: List[Tuple[str, List[str], str, str]] = [
    ("Connectivity", [
        "con1", "con2a", "con2b", "con2c", "con2d", "con2e", "con2f", "con2g",
        "con3", "con4", "con5", "con6", "con7", "con8", "con9", "con10",
        "con11", "con12", "con13", "con14", "con15", "con16", "con17", "internet_use",
        "con24", "con25", "con26", "con27", "con28", "con29",
        "con30a", "con30b", "con30c", "con30d", "con30e", "con30f", "con30g", "con30h",
        "con31a", "con31b", "con31c", "con31d", "con31e", "con31f", "con31g", "con31h", "con32",
    ], "Access to devices, connectivity, phone ownership, internet access, and digital capability.",
     "Check parent routing; especially no-phone/no-smartphone branches and follow-up questions."),

    ("Digital Safety", [
        "con18", "con19", "con20", "con21", "con22", "con23", "fin47", "fin48f",
    ], "Device protection, scam exposure, unwanted content, identity misuse, and privacy-related concerns.",
     "Phone questions may be module/economy-specific; verify eligible population and survey coverage."),

    ("Financial Access", [
        "account_fin", "account_mob", "account", "dig_account", "fin2", "fin4", "fin5", "fin6",
        "fin7", "fin8", "fin9a", "fin9b", "fin10", "fin11_0", "fin11_1", "fin11_2",
        "fin11a", "fin11b", "fin11c", "fin11d", "fin11e", "fin11f",
        "fin13_1", "fin13a", "fin13b", "fin13c", "fin13d", "fin13e", "fin13f", "fin13f_1",
        "fin14a", "fin14b", "fin14c", "fin14d", "fin14e", "fin15", "fin16", "fin17a", "fin17b",
        "fin17c", "fin17d", "fin17e", "fin17f", "fin18", "fin19", "fin48a", "fin48b", "fin48c",
        "fin46", "fin48d", "fin48e", "fin49a", "fin49b", "fin49c", "fin49d", "fin49e", "fin49f",
    ], "Account ownership, formal/informal financial-service access, cards, and barriers to access.",
     "Check account-holder and product-holder routing; distinguish access barriers from service use."),

    ("Digital Financial Usage", [
        "anydigpayment", "merchantpay_dig", "pay_utilities", "domestic_remittances",
        "receive_wages", "receive_transfers", "receive_pensions", "receive_agriculture",
        "fin3", "fin20", "fin21", "fin25e1", "fin25e2", "fin25e3", "fin25e4",
        "fin26a", "fin26b", "fin27", "fh1", "fin28", "fh2", "fin29", "fh2a",
        "fin30", "fin31a", "fin31b", "fin31c", "fin31d", "fin32", "fin33",
        "fin34a", "fin34b", "fin34c", "fin34d", "fin36", "fin36a", "fin37", "fin38",
        "fin39a", "fin39b", "fin39c", "fin39d", "fin40", "fin41", "fin41a",
        "fin42", "fin43a", "fin43b", "fin43c", "fin43d",
    ], "Digital payments, digital transfers, digital merchant activity, and digital use of accounts.",
     "Many variables are conditional on having a payment, account, wage, transfer, or remittance."),

    ("Financial Resilience", [
        "saved", "borrowed", "fin22a", "fin22a_1", "fin22b", "fin22c", "fin22d", "fin22e",
        "fin22f", "fin22g", "fin22h", "fin23", "fin24", "fin24a", "fin24b", "fin24c",
        "fin24d1", "fin24d2", "fin24d3", "fin35", "fin44", "fin45", "fin50", "fin51",
    ], "Saving, borrowing, emergency funds, shocks, financial stress, and ability to withstand hardship.",
     "Do not interpret borrowing or financial worry as automatically positive/negative resilience."),
]

# Existing 34-candidate register is optional. The script will also run without it.
EXISTING_REGISTER_NAME = "fi_indicator_selection_register.csv"


def find_data_path(cli_path: str | None) -> Path:
    if cli_path:
        path = Path(cli_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return path
    candidates = [
        DEFAULT_DATA_PATH,
        PROJECT_ROOT / "data" / "financial_inclusion" / "findex_microdata_2025_labelled_update112425.csv",
        PROJECT_ROOT / "findex_microdata_2025_labelled_update112425.csv",
        Path.cwd() / "data" / "financial_inclusion" / "raw" / "findex_microdata_2025_labelled_update112425.csv",
    ]
    for path in candidates:
        if path.exists():
            return path.resolve()
    raise FileNotFoundError(
        "Could not locate findex_microdata_2025_labelled_update112425.csv. "
        "Pass its location with --data <path>."
    )


def build_candidate_map() -> Dict[str, dict]:
    result: Dict[str, dict] = {}
    for dimension, variables, rationale, routing_note in CANDIDATE_GROUPS:
        for variable in variables:
            if variable in result:
                raise ValueError(f"Duplicate candidate mapping: {variable}")
            result[variable] = {
                "proposed_dimension": dimension,
                "discovery_rationale": rationale,
                "routing_review_note": routing_note,
            }
    return result


def load_existing_register(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["variable", "dimension", "verification_status", "final_decision"])
    register = pd.read_csv(path, dtype={"variable": "string"})
    if "variable" not in register.columns:
        raise ValueError(f"Existing register has no 'variable' column: {path}")
    return register


def normalise_missing(series: pd.Series) -> pd.Series:
    # Only actual CSV missing values are treated as missing here. Special
    # response codes (e.g. don't know/refused) are NOT recoded or removed.
    return series.isna()


def main() -> None:
    parser = argparse.ArgumentParser(description="Expanded candidate discovery for Component 02.")
    parser.add_argument("--data", default=None, help="Path to the original labelled microdata CSV.")
    parser.add_argument("--register", default=None, help="Optional previous 34-feature register CSV.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory.")
    args = parser.parse_args()

    data_path = find_data_path(args.data)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    register_path = Path(args.register).expanduser().resolve() if args.register else DEFAULT_REGISTER_PATH
    if not register_path.exists():
        # Also check a register placed beside the script or in the current directory.
        for candidate in [Path.cwd() / EXISTING_REGISTER_NAME, Path(__file__).resolve().parent / EXISTING_REGISTER_NAME]:
            if candidate.exists():
                register_path = candidate.resolve()
                break

    print(f"[INFO] Dataset: {data_path}")
    print(f"[INFO] Output:  {output_dir}")
    print("[INFO] Reading source data (read-only)...")
    df = pd.read_csv(data_path, low_memory=False)
    existing = load_existing_register(register_path)
    candidate_map = build_candidate_map()

    # Keep only variables that actually exist in the loaded CSV.
    existing_vars = set(existing["variable"].dropna().astype(str))
    rows = []
    for variable, info in candidate_map.items():
        if variable not in df.columns:
            continue
        old = existing.loc[existing["variable"].astype(str).eq(variable)]
        old_row = old.iloc[0].to_dict() if not old.empty else {}
        rows.append({
            "variable": variable,
            "proposed_dimension": info["proposed_dimension"],
            "discovery_status": "EXISTING_CANDIDATE" if variable in existing_vars else "NEW_CANDIDATE",
            "previous_dimension": old_row.get("dimension", ""),
            "previous_verification_status": old_row.get("verification_status", "NOT_IN_PREVIOUS_REGISTER"),
            "previous_primary_model_status": old_row.get("primary_model_status", "NOT_IN_PREVIOUS_REGISTER"),
            "previous_final_decision": old_row.get("final_decision", "NOT_IN_PREVIOUS_REGISTER"),
            "discovery_rationale": info["discovery_rationale"],
            "routing_review_note": info["routing_review_note"],
            "codebook_verification_required": True,
            "feature_approval": "NOT_YET_ASSESSED",
        })

    inventory = pd.DataFrame(rows).sort_values(["proposed_dimension", "discovery_status", "variable"])
    if inventory.empty:
        raise RuntimeError("No mapped candidate variables were found in the dataset columns.")

    # Diagnostics use observed non-null values only. No assumptions are made
    # about whether a missing value is structural, skipped, or non-response.
    diagnostic_rows = []
    economy_rows = []
    economy_col = "economy" if "economy" in df.columns else None

    for variable in inventory["variable"]:
        s = df[variable]
        missing_n = int(normalise_missing(s).sum())
        nonmissing_n = int(s.notna().sum())
        unique_n = int(s.nunique(dropna=True))
        valid_economies = 0
        economies_total = int(df[economy_col].nunique(dropna=True)) if economy_col else None

        if economy_col:
            grouped = df.groupby(economy_col, dropna=False)[variable]
            for economy, values in grouped:
                n_total = int(values.size)
                n_nonmissing = int(values.notna().sum())
                economy_rows.append({
                    "variable": variable,
                    "economy": economy,
                    "n_total": n_total,
                    "n_nonmissing": n_nonmissing,
                    "n_missing": n_total - n_nonmissing,
                    "nonmissing_percent": round(100 * n_nonmissing / n_total, 3) if n_total else None,
                })
                if n_nonmissing > 0:
                    valid_economies += 1

        # Compact observed value distribution, preserving all original codes.
        value_counts = s.value_counts(dropna=True).head(12)
        top_values = "; ".join(f"{str(k)}:{int(v)}" for k, v in value_counts.items())
        diagnostic_rows.append({
            "variable": variable,
            "proposed_dimension": inventory.loc[inventory.variable.eq(variable), "proposed_dimension"].iloc[0],
            "n_total": int(len(s)),
            "n_nonmissing": nonmissing_n,
            "n_missing": missing_n,
            "missing_percent": round(100 * missing_n / len(s), 3) if len(s) else None,
            "observed_unique_values": unique_n,
            "top_observed_values_counts": top_values,
            "economies_with_any_nonmissing": valid_economies if economy_col else None,
            "economies_total": economies_total,
            "economy_coverage_percent": round(100 * valid_economies / economies_total, 3)
                if economy_col and economies_total else None,
            "routing_status": "NOT_INFERRED_REQUIRES_CODEBOOK_AND_PARENT_CHECK",
            "missingness_interpretation": "NOT_CLASSIFIED_BY_THIS_SCRIPT",
        })

    diagnostics = pd.DataFrame(diagnostic_rows)
    economy_coverage = pd.DataFrame(economy_rows)

    summary = (inventory.groupby("proposed_dimension", dropna=False)
               .agg(candidate_count=("variable", "count"),
                    new_candidate_count=("discovery_status", lambda x: int((x == "NEW_CANDIDATE").sum())),
                    existing_candidate_count=("discovery_status", lambda x: int((x == "EXISTING_CANDIDATE").sum())))
               .reset_index())
    summary = summary.rename(columns={"proposed_dimension": "dimension"})

    # Identify dataset columns not in the proposed pool for later review, without
    # automatically treating demographic/design variables as features.
    mapped = set(inventory["variable"])
    excluded_metadata = {
        "year", "economy", "economycode", "regionwb", "pop_adult", "wpid_random", "wgt",
        "female", "age", "educ", "inc_q", "emp_in", "urbanicity",
    }
    unmapped = pd.DataFrame({
        "variable": [c for c in df.columns if c not in mapped],
        "column_role": ["METADATA_OR_DESIGN_VARIABLE" if c in excluded_metadata else "UNMAPPED_REQUIRES_REVIEW" for c in df.columns if c not in mapped],
        "review_note": [
            "Not automatically treated as a substantive feature; consider as demographic/control/stratification variable."
            if c in excluded_metadata else
            "Dataset column not yet mapped to one of the five dimensions; inspect codebook before deciding."
            for c in df.columns if c not in mapped
        ],
    })

    # Output numbering continues after Stage 2N's 45-51 series.
    files = {
        "52_expanded_candidate_inventory.csv": inventory,
        "53_expanded_candidate_summary_by_dimension.csv": summary,
        "54_candidate_coverage_diagnostics.csv": diagnostics,
        "55_candidate_economy_coverage.csv": economy_coverage,
        "56_unmapped_dataset_columns_for_review.csv": unmapped,
    }
    for filename, frame in files.items():
        frame.to_csv(output_dir / filename, index=False, encoding="utf-8-sig")
        print(f"[SAVED] {output_dir / filename} ({len(frame):,} rows)")

    report_lines = [
        "# Stage 2O-A — Expanded Candidate Feature Discovery",
        "",
        f"- Source file: `{data_path.name}`",
        f"- Rows: {len(df):,}",
        f"- Dataset columns: {len(df.columns):,}",
        f"- Economies: {df['economy'].nunique(dropna=True):,}" if "economy" in df.columns else "- Economies: not available",
        f"- Mapped candidate variables: {len(inventory):,}",
        f"- New candidates not in previous register: {(inventory['discovery_status'] == 'NEW_CANDIDATE').sum():,}",
        f"- Previously registered candidates: {(inventory['discovery_status'] == 'EXISTING_CANDIDATE').sum():,}",
        "",
        "## Candidate counts by proposed dimension",
        "",
        summary.to_markdown(index=False),
        "",
        "## Interpretation and limitations",
        "",
        "1. This is a broad candidate inventory, not a final feature-selection decision.",
        "2. Proposed dimension assignments must be checked against the official codebook and research definitions.",
        "3. Non-missing coverage is descriptive only. This script does not infer conditional eligibility or classify structural missingness.",
        "4. Special response codes are retained as observed; no recoding or imputation is performed.",
        "5. Economy coverage means at least one non-missing response in an economy, not adequate representativeness or comparability.",
        "6. Variables with conditional routing remain eligible for further evaluation if their parent conditions and eligible populations can be established.",
        "7. No model is trained and no existing 5D_k5 baseline artefact is modified.",
        "",
        "## Next action",
        "Review the inventory and unmapped columns, then perform Stage 2O-B codebook/routing verification and conditional-eligibility diagnostics before ranking or approving features.",
    ]
    report_path = output_dir / "57_stage2o_a_candidate_discovery_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"[SAVED] {report_path}")

    summary_json = {
        "source_file": data_path.name,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "economy_count": int(df["economy"].nunique(dropna=True)) if "economy" in df.columns else None,
        "candidate_count": int(len(inventory)),
        "new_candidate_count": int((inventory["discovery_status"] == "NEW_CANDIDATE").sum()),
        "existing_candidate_count": int((inventory["discovery_status"] == "EXISTING_CANDIDATE").sum()),
        "output_directory": str(output_dir),
        "models_trained": False,
        "imputation_performed": False,
        "raw_data_modified": False,
    }
    (output_dir / "58_stage2o_a_run_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print("\n[COMPLETE] Stage 2O-A candidate discovery finished. No features have been approved.")
    print(json.dumps(summary_json, indent=2))


if __name__ == "__main__":
    main()
