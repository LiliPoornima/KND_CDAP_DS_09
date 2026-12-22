"""
Stage 2O-C — Targeted Redundancy and Conditional Eligibility Assessment

Uses ONLY the existing 34 variables in fi_indicator_selection_register.csv.
Does not add candidates, recode values, impute missing data, train models,
or change the 5D_k5 baseline.

The script:
1. Reads the 34-variable register and raw columns for those variables only.
2. Produces targeted pairwise co-observation/association diagnostics for
   conceptually overlapping pairs.
3. Reuses Stage 2M/2N reports as evidence (no rerun).
4. Creates a reviewer decision worksheet for keep / conditional keep /
   hold / exclude decisions. It does not make automatic final decisions.

Run from repository root:
python scripts/financial_inclusion/c02_stage2o_c_redundancy_conditional_assessment.py
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
REGISTER = ROOT / "outputs/financial_inclusion/reports/01_data_preparation/fi_indicator_selection_register.csv"
STAGE2 = ROOT / "outputs/financial_inclusion/reports/05_conditional_feature_expansion"
PREVIOUS = ROOT / "outputs/financial_inclusion/reports/07_focused_34_feature_evaluation/81_stage2o_b_focused_34_candidate_evaluation.csv"
OUT = ROOT / "outputs/financial_inclusion/reports/08_redundancy_conditional_assessment"

PAIRS = [
    ("con1", "internet_use", "Phone ownership versus internet use: complementary access dimensions"),
    ("con9", "con12", "Phone type versus frequency of phone use"),
    ("con24", "con25", "Internet use in past 7 days versus conditional past-3-month follow-up"),
    ("con25", "con26", "Internet use in past 3 months versus frequency among users"),
    ("account", "account_fin", "Broad account ownership versus financial-institution account"),
    ("account", "account_mob", "Broad account ownership versus mobile-money account"),
    ("account", "dig_account", "Account ownership versus digital-payment account"),
    ("account_fin", "account_mob", "Financial-institution account versus mobile-money account"),
    ("anydigpayment", "merchantpay_dig", "Any digital payment versus digital merchant payment"),
    ("anydigpayment", "pay_utilities", "Broad digital payment versus utility payment method"),
    ("fin3", "dig_account", "Use of card/phone to access account versus digital-account indicator"),
    ("fin26a", "fin26b", "Online bill payment versus online purchasing"),
    ("con18", "con19", "Phone lock setup versus ability to change security credential"),
    ("con21", "con22", "Scam solicitation exposure versus sending money to unknown person"),
    ("con21", "con23", "Scam exposure versus unwanted/offensive content exposure"),
    ("saved", "borrowed", "Saving versus borrowing behaviour"),
    ("fin24", "fin24a", "Emergency funding source versus difficulty raising emergency funds"),
    ("fin24", "fin24b", "Emergency funding source versus household income-loss coping duration"),
    ("fin24a", "fin24b", "Emergency funding difficulty versus income-loss coping duration"),
]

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
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--register", type=Path, default=REGISTER)
    p.add_argument("--previous-evaluation", type=Path, default=PREVIOUS)
    p.add_argument("--stage2-dir", type=Path, default=STAGE2)
    p.add_argument("--output-dir", type=Path, default=OUT)
    return p.parse_args()

def cramers_v(x, y):
    table = pd.crosstab(x, y)
    if table.empty or min(table.shape) < 2:
        return np.nan
    obs = table.to_numpy(dtype=float)
    total = obs.sum()
    if total <= 1:
        return np.nan
    row = obs.sum(axis=1, keepdims=True)
    col = obs.sum(axis=0, keepdims=True)
    expected = row @ col / total
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum((obs - expected) ** 2 / expected)
    phi2 = chi2 / total
    r, k = obs.shape
    # Bias-corrected Cramer's V
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(total - 1, 1))
    rcorr = r - ((r - 1) ** 2) / max(total - 1, 1)
    kcorr = k - ((k - 1) ** 2) / max(total - 1, 1)
    denom = min(kcorr - 1, rcorr - 1)
    return float(np.sqrt(phi2corr / denom)) if denom > 0 else np.nan

def main():
    a = parse_args()
    for p, label in [(a.data, "dataset"), (a.register, "register"), (a.previous_evaluation, "Stage 2O-B evaluation")]:
        if not p.exists():
            raise FileNotFoundError(f"{label} not found: {p}")

    a.output_dir.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(a.register, low_memory=False)
    prev = pd.read_csv(a.previous_evaluation, low_memory=False)
    if not {"variable", "dimension"}.issubset(reg.columns):
        raise ValueError("Register must contain variable and dimension columns.")

    header = pd.read_csv(a.data, nrows=0, low_memory=False)
    colmap = {str(c).lower(): c for c in header.columns}
    variables = reg["variable"].astype(str).tolist()
    absent = [v for v in variables if v.lower() not in colmap]
    if absent:
        raise ValueError("Register variables missing from dataset: " + ", ".join(absent))
    actual = [colmap[v.lower()] for v in variables]
    econ = next((colmap[k] for k in ["economy", "economycode", "economy_code"] if k in colmap), None)
    usecols = actual + ([econ] if econ else [])
    print(f"Loading only the {len(actual)} registered feature columns...")
    df = pd.read_csv(a.data, usecols=list(dict.fromkeys(usecols)), low_memory=False)

    # Targeted pair diagnostics: no recoding and no claim that association means duplication.
    pair_rows = []
    for left, right, rationale in PAIRS:
        if left.lower() not in colmap or right.lower() not in colmap:
            pair_rows.append({"variable_a": left, "variable_b": right, "rationale": rationale,
                              "status": "Variable absent from dataset"})
            continue
        x, y = colmap[left.lower()], colmap[right.lower()]
        both = df[x].notna() & df[y].notna()
        n_both = int(both.sum())
        denom = int((df[x].notna() | df[y].notna()).sum())
        pair_rows.append({
            "variable_a": x, "variable_b": y, "rationale": rationale,
            "n_both_nonmissing": n_both,
            "co_observation_percent_of_union": round(n_both / denom * 100, 3) if denom else np.nan,
            "cramers_v_raw_codes": cramers_v(df.loc[both, x], df.loc[both, y]) if n_both else np.nan,
            "exact_raw_code_agreement_percent": round((df.loc[both, x].astype(str) == df.loc[both, y].astype(str)).mean() * 100, 3) if n_both else np.nan,
            "interpretation_warning": "Raw-code association/agreement is descriptive only; differing question universes and code meanings prevent automatic redundancy decisions.",
            "status": "Review pair with codebook and eligible population",
        })
    pair_df = pd.DataFrame(pair_rows)

    # Build a concise reviewer worksheet based on Stage 2O-B outputs.
    keep_cols = [
        "variable", "dimension", "meaning", "codes", "skip_condition",
        "verification_status", "provisional_priority", "selection_rationale",
        "issue", "nonmissing_percent", "economies_with_any_nonmissing",
        "stage2o_review_flags",
    ]
    available_cols = [c for c in keep_cols if c in prev.columns]
    review = prev[available_cols].copy()
    review["conceptual_relevance_decision"] = "PENDING REVIEW"
    review["redundancy_decision"] = "PENDING TARGETED PAIR REVIEW"
    review["conditional_eligibility_decision"] = "PENDING"
    review["coverage_adequacy_decision"] = "PENDING"
    review["final_stage2o_c_decision"] = "PENDING"
    review["reviewer_reason"] = ""

    # Evidence reuse index only; do not recalculate Stage 2M/2N.
    evidence = pd.DataFrame([
        {"file": f, "exists": (a.stage2_dir / f).exists(), "reused_not_recomputed": True}
        for f in STAGE2_FILES
    ])

    pair_df.to_csv(a.output_dir / "90_stage2o_c_targeted_pair_diagnostics.csv", index=False)
    review.to_csv(a.output_dir / "91_stage2o_c_34_feature_decision_worksheet.csv", index=False)
    evidence.to_csv(a.output_dir / "92_stage2o_c_stage2m_stage2n_evidence_index.csv", index=False)

    report = [
        "# Stage 2O-C — Targeted Redundancy and Conditional Eligibility Assessment",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Scope",
        "- Existing 34 candidate features only.",
        "- Targeted conceptual pairs only; no whole-dataset column discovery.",
        "- Stage 2M/2N reports indexed and reused; not rerun.",
        "- No recoding, imputation, training or final feature approvals.",
        "",
        "## Interpretation safeguards",
        "- Cramer's V and exact raw-code agreement are descriptive diagnostics, not proof of redundancy.",
        "- Do not compare raw codes as if they share identical meanings.",
        "- Conditional variables must be assessed within their documented eligible population.",
        "- Structural missingness must not be interpreted as a negative answer.",
        "- Keep con24 codes 3 and 4 unresolved until authoritative meanings are confirmed.",
        "- Keep the fin26a/fin26b outside-account response issue unresolved until documented.",
        "- Preserve the 5D_k5 baseline without modification.",
        "",
        "## Targeted pairs",
        pair_df[["variable_a", "variable_b", "rationale", "n_both_nonmissing", "cramers_v_raw_codes"]].to_markdown(index=False) if len(pair_df) else "No pairs.",
        "",
        "## Next step",
        "Review the 34-feature worksheet and targeted pairs. Record decisions with reasons. "
        "A feature may be retained conditionally where its question universe is clear and "
        "the eligible-population analysis is defensible. Only after decisions are documented "
        "should a small number of additional features be considered to fill demonstrated gaps.",
    ]
    (a.output_dir / "93_stage2o_c_run_report.md").write_text("\n".join(report), encoding="utf-8")

    summary = {
        "stage": "2O-C",
        "candidate_pool": "existing 34 only",
        "candidate_count": int(reg["variable"].nunique()),
        "targeted_pair_count": len(pair_df),
        "stage2m_stage2n_files_found": int(evidence["exists"].sum()),
        "recoding": False, "imputation": False, "model_training": False,
        "baseline_5D_k5_modified": False, "final_approvals": 0,
        "output_dir": str(a.output_dir.resolve()),
    }
    (a.output_dir / "94_stage2o_c_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Stage 2O-C completed.")
    print(f"Candidate features: {summary['candidate_count']}")
    print(f"Targeted pairs: {len(pair_df)}")
    print(f"Stage 2M/2N files found: {summary['stage2m_stage2n_files_found']}/12")
    print(f"Outputs: {a.output_dir.resolve()}")

if __name__ == "__main__":
    main()
