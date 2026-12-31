"""Fairness and SHAP analysis of the home- and unseen-country models.

Uses the split, scenarios, and models of ``cr_country_transfer``. Run from the
repository root:

    python -m backend.src.credit_risk.experiments.cr_transfer_fairness_shap
"""

import argparse
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import balanced_accuracy_score

from backend.src.credit_risk.bondora.audit import (
    DEFAULT_DATA_PATH,
    DEFAULT_GNI_DIR,
    cr_find_gni_file,
)
from backend.src.credit_risk.bondora.data_loader import cr_load_bondora_data
from backend.src.credit_risk.bondora.preprocessing import (
    STUDY_COUNTRIES,
    cr_prepare_bondora_dataset,
)
from backend.src.credit_risk.common.cr_models import (
    MODEL_NAMES,
    RANDOM_STATE,
    cr_fit_calibrated_model,
    cr_predict_default_probability,
)
from backend.src.credit_risk.common.cr_neutral_features import (
    cr_load_gni_per_capita,
)
from backend.src.credit_risk.experiments.cr_country_transfer import (
    HOME,
    UNSEEN,
    cr_select_training_countries,
    cr_split_by_borrower,
)
from backend.src.credit_risk.fairness.cr_fairness import (
    cr_analyze_group_fairness,
    cr_bin_age_groups,
    cr_bootstrap_group_fairness,
)


DEFAULT_OUTPUT_DIR = Path("outputs/credit_risk/bondora/transfer_fairness_shap")
EXPLAINED_MODEL = "LightGBM"
AUDIT_GROUPS = ["credit_history", "age", "gender"]
# Under half of Spanish loans have a known gender (see the audit report).
GENDER_UNUSABLE_COUNTRIES = {"ESP"}


def cr_select_balanced_threshold(target: pd.Series, probability: np.ndarray) -> float:
    """Return the cut-off with the best balanced accuracy.

    The best-F1 cut-off flags nearly everyone where defaults are common.
    """

    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    scores = [balanced_accuracy_score(target, probability >= cut) for cut in grid]
    return float(grid[int(np.argmax(scores))])


def cr_explain_tree_model(
    fitted: dict[str, Any], features: pd.DataFrame
) -> pd.DataFrame:
    """Summarise SHAP values of one boosted-tree model by feature.

    ``direction`` is the rank correlation of a feature with its SHAP value:
    positive means that higher values raise predicted risk.
    """

    pipeline = fitted["model"]
    inputs = pd.DataFrame(
        pipeline[:-1].transform(features), columns=features.columns
    )
    values = shap.TreeExplainer(pipeline[-1]).shap_values(inputs.to_numpy())
    if isinstance(values, list):
        values = values[1]
    attributions = pd.DataFrame(values, columns=features.columns)
    importance = attributions.abs().mean()
    summary = pd.DataFrame(
        {
            "mean_absolute_shap": importance,
            "importance_share": importance / importance.sum(),
            "rank": importance.rank(ascending=False, method="first").astype(int),
            "direction": inputs.corrwith(attributions, method="spearman"),
        }
    )
    return summary.rename_axis("feature").reset_index().sort_values("rank")


def cr_compare_importance(importance: pd.DataFrame) -> pd.DataFrame:
    """Rank-correlate feature importance between every pair of models."""

    table = importance.pivot(
        index="feature", columns=["country", "scenario"], values="mean_absolute_shap"
    )
    return pd.DataFrame(
        [
            {
                "model_a": " ".join(a),
                "model_b": " ".join(b),
                "importance_rank_correlation": table[a].corr(
                    table[b], method="spearman"
                ),
            }
            for a, b in combinations(table.columns, 2)
        ]
    )


def cr_run_transfer_fairness_shap(
    prepared: dict[str, Any],
    *,
    model_names: list[str] | None = None,
    shap_sample_size: int = 2_000,
    n_bootstrap: int = 1_000,
) -> dict[str, pd.DataFrame]:
    """Audit every model, and explain one, on the same held-out applicants."""

    features, target = prepared["features"], prepared["target"]
    groups, country = prepared["groups"], prepared["context"]["country"]
    partition = cr_split_by_borrower(prepared["context"]["borrower_id"])
    group_tables, gap_tables, shap_tables = [], [], []

    for code in STUDY_COUNTRIES:
        test = (country == code) & (partition == "test")
        explained = features[test].sample(
            min(shap_sample_size, int(test.sum())), random_state=RANDOM_STATE
        )
        for name in model_names or MODEL_NAMES:
            for scenario in (HOME, UNSEEN):
                print(f"{code} | {name} | {scenario}", flush=True)
                allowed = country.isin(cr_select_training_countries(scenario, code))
                train = allowed & (partition == "train")
                validation = allowed & (partition == "validation")
                fitted = cr_fit_calibrated_model(
                    name,
                    features[train],
                    target[train],
                    features[validation],
                    target[validation],
                )
                threshold = cr_select_balanced_threshold(
                    target[validation], fitted["validation_probability"]
                )
                flagged = (
                    cr_predict_default_probability(fitted, features[test]) >= threshold
                ).astype(int)
                labels = {
                    "country": code,
                    "model": name,
                    "scenario": scenario,
                    "threshold": threshold,
                }
                for attribute in AUDIT_GROUPS:
                    if attribute == "gender" and code in GENDER_UNUSABLE_COUNTRIES:
                        continue
                    membership = groups.loc[test, attribute]
                    if attribute == "age":
                        membership = cr_bin_age_groups(membership)
                    point = cr_analyze_group_fairness(
                        target[test], flagged, membership, attribute_name=attribute
                    )
                    gaps = cr_bootstrap_group_fairness(
                        target[test],
                        flagged,
                        membership,
                        attribute_name=attribute,
                        n_bootstrap=n_bootstrap,
                        random_state=RANDOM_STATE,
                    )["disparity_confidence_intervals"]
                    group_tables.append(point["group_metrics"].assign(**labels))
                    gap_tables.append(gaps.assign(**labels))
                if name == EXPLAINED_MODEL:
                    shap_tables.append(
                        cr_explain_tree_model(fitted, explained).assign(**labels)
                    )

    def combine(tables: list[pd.DataFrame]) -> pd.DataFrame:
        table = pd.concat(tables, ignore_index=True)
        first = ["country", "model", "scenario", "threshold"]
        return table[first + [column for column in table if column not in first]]

    results = {
        "fairness_by_group": combine(group_tables),
        "fairness_gaps": combine(gap_tables),
    }
    if shap_tables:
        results["shap_importance"] = combine(shap_tables)
        results["shap_agreement"] = cr_compare_importance(results["shap_importance"])
    return results


def main() -> None:
    """Run the analysis from the command line."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--gni", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    options = parser.parse_args()
    gni_path = options.gni or cr_find_gni_file(DEFAULT_GNI_DIR)

    prepared = cr_prepare_bondora_dataset(
        cr_load_bondora_data(options.data), cr_load_gni_per_capita(gni_path)
    )
    results = cr_run_transfer_fairness_shap(prepared)
    options.output.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(options.output / f"{name}.csv", index=False)
    print(f"\nSaved to {options.output}")


if __name__ == "__main__":
    main()
