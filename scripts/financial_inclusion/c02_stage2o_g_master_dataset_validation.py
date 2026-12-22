
from pathlib import Path
import json
import pandas as pd

# ============================================================
# STAGE 2O-G: MASTER DATASET VALIDATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = (
    PROJECT_ROOT
    / "data/financial_inclusion/raw/"
    / "findex_microdata_2025_labelled_update112425.csv"
)

STAGE1_PATH = (
    PROJECT_ROOT
    / "outputs/financial_inclusion/processed/"
    / "c02_analysis_dataset_stage1.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/financial_inclusion/reports/"
    / "12_master_dataset_validation"
)

PROCESSED_DIR = (
    PROJECT_ROOT / "outputs/financial_inclusion/processed"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------

if not RAW_PATH.exists():
    raise FileNotFoundError(f"Raw dataset not found: {RAW_PATH}")

if not STAGE1_PATH.exists():
    raise FileNotFoundError(f"Stage 1 dataset not found: {STAGE1_PATH}")

raw = pd.read_csv(RAW_PATH, low_memory=False)
stage1 = pd.read_csv(STAGE1_PATH, low_memory=False)

print("Raw dataset:", raw.shape)
print("Stage 1 dataset:", stage1.shape)

# ------------------------------------------------------------
# 2. Verify essential columns
# ------------------------------------------------------------

required = [
    "wpid_random", "economy", "economycode", "wgt",
    "con1", "con18", "con19", "con21", "con22",
    "con24", "con25", "con26", "account",
    "account_fin", "account_mob", "fin24", "fin24a"
]

missing_raw = [c for c in required if c not in raw.columns]
missing_stage1 = [c for c in required if c not in stage1.columns]

if missing_raw:
    raise ValueError(f"Missing columns in raw dataset: {missing_raw}")

if missing_stage1:
    # con24 is expected to be absent in Stage 1.
    allowed_missing = {"con24"}
    unexpected = [c for c in missing_stage1 if c not in allowed_missing]
    if unexpected:
        raise ValueError(
            f"Unexpected missing columns in Stage 1: {unexpected}"
        )

# ------------------------------------------------------------
# 3. Rebuild dataset by restoring con24 from raw data
# ------------------------------------------------------------

if len(raw) != len(stage1):
    raise ValueError(
        "Raw and Stage 1 row counts differ. "
        "Do not merge by row position."
    )

if raw["wpid_random"].duplicated().any():
    raise ValueError("Duplicate wpid_random values in raw dataset.")

if stage1["wpid_random"].duplicated().any():
    raise ValueError("Duplicate wpid_random values in Stage 1 dataset.")

raw_ids = raw["wpid_random"].astype(str).reset_index(drop=True)
stage1_ids = stage1["wpid_random"].astype(str).reset_index(drop=True)

if not raw_ids.equals(stage1_ids):
    raise ValueError(
        "Respondent order or IDs differ. "
        "A keyed merge is required; stopping safely."
    )

# Restore con24 from the original raw dataset.
if "con24" not in stage1.columns:
    con24_lookup = raw[["wpid_random", "con24"]]
    stage2g = stage1.merge(
        con24_lookup,
        on="wpid_random",
        how="left",
        validate="one_to_one"
    )
else:
    stage2g = stage1.copy()

# ------------------------------------------------------------
# 4. Correct eligibility flag name
# ------------------------------------------------------------

old_flag = "eligible_con25_con24_no_dk_refused"
new_flag = "eligible_con25_con24_no"

if old_flag in stage2g.columns:
    stage2g = stage2g.rename(columns={old_flag: new_flag})

# ------------------------------------------------------------
# 5. Validate account construction
# ------------------------------------------------------------

expected_account = (
    (raw["account_fin"] == 1) |
    (raw["account_mob"] == 1)
).astype(int)

account_comparison = pd.DataFrame({
    "raw_account": raw["account"],
    "constructed_account": expected_account
})

account_disagreements = int(
    (account_comparison["raw_account"] !=
     account_comparison["constructed_account"]).sum()
)

# ------------------------------------------------------------
# 6. Validate con25 routing exceptions
# ------------------------------------------------------------

expected_route = raw["con24"].eq(2)
con25_observed = raw["con25"].notna()
con25_substantive = raw["con25"].isin([1, 2])

outside_observed = con25_observed & ~expected_route
outside_substantive = con25_substantive & ~expected_route

routing_summary = {
    "con25_observed_outside_con24_2": int(outside_observed.sum()),
    "con25_substantive_outside_con24_2": int(
        outside_substantive.sum()
    ),
    "con24_codes_3_or_4": int(raw["con24"].isin([3, 4]).sum()),
}

# Preserve flags without recoding.
stage2g["flag_con25_observed_outside_expected_route"] = (
    outside_observed.astype(int)
)
stage2g["flag_con25_substantive_outside_expected_route"] = (
    outside_substantive.astype(int)
)
stage2g["flag_con24_unresolved_codes_3_4"] = (
    raw["con24"].isin([3, 4]).astype(int)
)

# ------------------------------------------------------------
# 7. Check missingness and zero-only columns
# ------------------------------------------------------------

all_zero_columns = []
all_missing_columns = []

for col in stage2g.columns:
    series = stage2g[col]

    if series.notna().sum() == 0:
        all_missing_columns.append(col)
    elif pd.api.types.is_numeric_dtype(series):
        if (series.dropna() == 0).all():
            all_zero_columns.append(col)

# ------------------------------------------------------------
# 8. Check key dataset integrity
# ------------------------------------------------------------

integrity = {
    "raw_rows": int(len(raw)),
    "stage1_rows": int(len(stage1)),
    "stage2g_rows": int(len(stage2g)),
    "raw_columns": int(raw.shape[1]),
    "stage1_columns": int(stage1.shape[1]),
    "stage2g_columns": int(stage2g.shape[1]),
    "economies": int(stage2g["economy"].nunique()),
    "duplicate_ids": int(stage2g["wpid_random"].duplicated().sum()),
    "missing_ids": int(stage2g["wpid_random"].isna().sum()),
    "account_union_disagreements": account_disagreements,
    "all_zero_columns": all_zero_columns,
    "all_missing_columns": all_missing_columns,
    **routing_summary
}

# ------------------------------------------------------------
# 9. Column-level audit
# ------------------------------------------------------------

column_audit = pd.DataFrame({
    "column": stage2g.columns,
    "dtype": [str(stage2g[c].dtype) for c in stage2g.columns],
    "non_missing_count": [
        int(stage2g[c].notna().sum()) for c in stage2g.columns
    ],
    "missing_count": [
        int(stage2g[c].isna().sum()) for c in stage2g.columns
    ],
    "missing_percent": [
        round(stage2g[c].isna().mean() * 100, 3)
        for c in stage2g.columns
    ],
    "zero_count": [
        int((stage2g[c] == 0).sum())
        if pd.api.types.is_numeric_dtype(stage2g[c])
        else None
        for c in stage2g.columns
    ]
})

# ------------------------------------------------------------
# 10. Save outputs
# ------------------------------------------------------------

dataset_path = PROCESSED_DIR / "c02_analysis_dataset_stage2g.csv"
audit_path = OUTPUT_DIR / "120_stage2g_column_audit.csv"
summary_path = OUTPUT_DIR / "121_stage2g_validation_summary.json"
report_path = OUTPUT_DIR / "122_stage2g_validation_report.md"

stage2g.to_csv(dataset_path, index=False)
column_audit.to_csv(audit_path, index=False)

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(integrity, f, indent=4)

report = f"""# Stage 2O-G: Master Dataset Validation

## Dataset
- Raw rows: {len(raw):,}
- Stage 1 rows: {len(stage1):,}
- Stage 2G rows: {len(stage2g):,}
- Economies: {stage2g['economy'].nunique()}

## Integrity
- Duplicate respondent IDs: {integrity['duplicate_ids']}
- Missing respondent IDs: {integrity['missing_ids']}
- Account union disagreements: {account_disagreements}

## Routing
- Observed con25 outside con24=2: {routing_summary['con25_observed_outside_con24_2']}
- Substantive con25 outside con24=2: {routing_summary['con25_substantive_outside_con24_2']}
- Respondents with con24 codes 3 or 4: {routing_summary['con24_codes_3_or_4']}

## Zero and missing-only columns
- All-zero columns: {all_zero_columns}
- All-missing columns: {all_missing_columns}

## Processing restrictions
- No recoding performed.
- No imputation performed.
- No scaling performed.
- No model training performed.
- No respondents removed.
"""

report_path.write_text(report, encoding="utf-8")

print("\nSTAGE 2O-G COMPLETED")
print(json.dumps(integrity, indent=4))
print("\nSaved dataset:", dataset_path)
print("Saved column audit:", audit_path)
print("Saved summary:", summary_path)
print("Saved report:", report_path)
