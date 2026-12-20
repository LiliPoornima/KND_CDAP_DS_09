from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency

ROOT = Path.cwd()

RAW = ROOT / "data/financial_inclusion/raw/findex_microdata_2025_labelled_update112425.csv"
OUT = ROOT / "outputs/financial_inclusion/reports/05_conditional_feature_expansion"

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW, low_memory=False)

REGISTER = pd.read_csv(
    OUT / "18_expanded_feature_selection_register.csv"
)

# Candidate variables, excluding reserved contextual variables.
variables = REGISTER.loc[
    REGISTER["proposed_dimension"] != "Reserved",
    "variable"
].drop_duplicates().tolist()

variables = [v for v in variables if v in df.columns]

# --------------------------------------------------------
# 1. Response coverage
# --------------------------------------------------------

coverage_rows = []

for variable in variables:
    s = df[variable]

    coverage_rows.append({
        "variable": variable,
        "non_missing": int(s.notna().sum()),
        "missing": int(s.isna().sum()),
        "missing_percent": round(s.isna().mean() * 100, 3),
        "unique_response_values": int(s.nunique(dropna=True))
    })

pd.DataFrame(coverage_rows).to_csv(
    OUT / "23_feature_coverage_for_selection.csv",
    index=False
)

# --------------------------------------------------------
# 2. Pairwise Cramer's V
# --------------------------------------------------------

def cramers_v(x, y):
    temp = pd.DataFrame({"x": x, "y": y}).dropna()

    if len(temp) < 10:
        return np.nan, len(temp)

    table = pd.crosstab(temp["x"], temp["y"])

    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan, len(temp)

    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    denominator = min(table.shape[0] - 1, table.shape[1] - 1)

    if denominator <= 0 or n == 0:
        return np.nan, len(temp)

    value = np.sqrt((chi2 / n) / denominator)

    return float(value), len(temp)

association_rows = []

for i, var1 in enumerate(variables):
    for var2 in variables[i + 1:]:
        value, n = cramers_v(df[var1], df[var2])

        association_rows.append({
            "variable_1": var1,
            "variable_2": var2,
            "cramers_v": round(value, 4) if pd.notna(value) else np.nan,
            "joint_observed_count": n,
            "review_flag": (
                "HIGH_ASSOCIATION_REVIEW"
                if pd.notna(value) and value >= 0.80
                else "REVIEW_IF_CONCEPTUALLY_OVERLAPPING"
            )
        })

association_df = pd.DataFrame(association_rows)

association_df.to_csv(
    OUT / "24_pairwise_feature_associations.csv",
    index=False
)

# --------------------------------------------------------
# 3. Within-dimension associations
# --------------------------------------------------------

within_rows = []

dimension_map = dict(zip(
    REGISTER["variable"],
    REGISTER["proposed_dimension"]
))

for _, row in association_df.iterrows():
    v1 = row["variable_1"]
    v2 = row["variable_2"]

    d1 = dimension_map.get(v1)
    d2 = dimension_map.get(v2)

    if d1 == d2:
        within_rows.append({
            **row.to_dict(),
            "dimension": d1
        })

pd.DataFrame(within_rows).to_csv(
    OUT / "25_within_dimension_redundancy_review.csv",
    index=False
)

print("\nFEATURE REDUNDANCY AUDIT COMPLETED")
print("Candidate variables:", len(variables))
print("Pairwise comparisons:", len(association_df))

print("\nCreated:")
print("23_feature_coverage_for_selection.csv")
print("24_pairwise_feature_associations.csv")
print("25_within_dimension_redundancy_review.csv")

print("\nThese are exploratory association results.")
print("No variables automatically approved or removed.")
print("No scores calculated.")
print("No clustering performed.")
