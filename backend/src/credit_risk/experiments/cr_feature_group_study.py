"""Compare behavioural feature groups across three models on Home Credit.

Answers three proposal questions with one protocol:

* RQ1 and RQ5: what does each behavioural feature group add to conventional
  features, and what is lost when it is removed from the full set?
* RQ4: are SHAP explanations stable when a model is refitted, and do
  different model types give the same explanation?
* RQ6: how do performance, calibration, fairness, and stability compare?

Every model uses the same saved train, validation, and test rows. Settings,
calibration, and thresholds use validation rows only. Age and gender are used
to audit the results and are never predictors.

Run with ``python -m backend.src.credit_risk.experiments.cr_feature_group_study``.
"""

import argparse
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from backend.src.credit_risk.common.cr_evaluation import (
    cr_analyze_probability_thresholds,
    cr_bootstrap_paired_binary_performance,
    cr_evaluate_binary_probabilities,
)
from backend.src.credit_risk.common.cr_models import (
    MODEL_CANDIDATES,
    CrPlattCalibrator,
)
from backend.src.credit_risk.fairness.cr_explanation_stability import (
    cr_compare_explanation_stability,
)
from backend.src.credit_risk.fairness.cr_fairness import (
    cr_analyze_group_fairness,
    cr_bin_age_groups,
    cr_bootstrap_paired_group_fairness_difference,
)
from backend.src.credit_risk.home_credit.preprocessing import TARGET_COLUMN
from backend.src.credit_risk.home_credit.training import (
    cr_train_home_credit_lightgbm,
    cr_train_home_credit_logistic_regression,
    cr_train_home_credit_random_forest,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]
HOME_OUTPUT = PROJECT_ROOT / "outputs" / "credit_risk" / "home_credit"
DEFAULT_PREPARED = HOME_OUTPUT / "completion_run" / "prepared"
DEFAULT_OUTPUT = HOME_OUTPUT / "feature_group_study"

# Each behavioural group is one linked history table, found by column prefix.
BEHAVIOUR_PREFIXES = {
    "bureau_history": "BUREAU_",
    "previous_applications": "PREVIOUS_",
    "installment_payments": "INSTALLMENT_",
    "pos_cash_loans": "POS_CASH_",
    "credit_card_use": "CREDIT_CARD_",
}
EXTERNAL_SCORES = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "MEAN_EXTERNAL_SCORE"]
AUDIT_GROUPS = {"age": "AGE_YEARS", "gender": "CODE_GENDER"}
RESAMPLE_STATES = [42, 43, 44, 45, 46]
TRAINING_FRACTION = 0.7
EXPLAINED_ROWS = 100


def cr_behaviour_groups(features: list[str]) -> dict[str, list[str]]:
    """Return the behavioural feature groups present in the prepared data."""

    groups = {
        name: [column for column in features if column.startswith(prefix)]
        for name, prefix in BEHAVIOUR_PREFIXES.items()
    }
    empty = [name for name, columns in groups.items() if not columns]
    if empty:
        raise ValueError(f"No columns found for feature groups: {empty}")
    return groups


def cr_feature_scenarios(features: list[str]) -> list[dict[str, Any]]:
    """List every feature set to fit, with the set it is compared against."""

    groups = cr_behaviour_groups(features)
    behaviour = {column for columns in groups.values() for column in columns}

    def scenario(name: str, design: str, group: str, reference: str, keep: Any) -> dict:
        return {
            "scenario": name,
            "design": design,
            "feature_group": group,
            "reference": reference,
            "columns": [column for column in features if keep(column)],
        }

    conventional = "conventional_only"
    scenarios = [
        scenario("full", "full", "", "", lambda c: True),
        scenario(conventional, "remove", "all_behaviour", "full", lambda c: c not in behaviour),
        scenario("behaviour_only", "behaviour_only", "", "full", lambda c: c in behaviour),
        scenario(
            "without_external_scores",
            "remove",
            "external_scores",
            "full",
            lambda c: c not in EXTERNAL_SCORES,
        ),
    ]
    for name, columns in groups.items():
        chosen = set(columns)
        scenarios.append(
            scenario(f"without_{name}", "remove", name, "full", lambda c: c not in chosen)
        )
        scenarios.append(
            scenario(
                f"conventional_plus_{name}",
                "add",
                name,
                conventional,
                lambda c: c not in behaviour or c in chosen,
            )
        )
    return scenarios


def _probability(model: Pipeline, data: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return model.predict_proba(data[columns])[:, list(model.classes_).index(1)]


def _choose_lightgbm_settings(
    train: pd.DataFrame, validation: pd.DataFrame
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Pick the tree size by validation ROC-AUC using all features."""

    features = [column for column in train.columns if column != TARGET_COLUMN]
    rows = []
    for settings in MODEL_CANDIDATES["LightGBM"]:
        model = cr_train_home_credit_lightgbm(train, settings=settings)
        score = roc_auc_score(
            validation[TARGET_COLUMN], _probability(model, validation, features)
        )
        rows.append({**settings, "validation_roc_auc": float(score)})
    table = pd.DataFrame(rows)
    best = MODEL_CANDIDATES["LightGBM"][int(table["validation_roc_auc"].idxmax())]
    return best, table


def _audit_values(groups: pd.DataFrame) -> dict[str, pd.Series]:
    values = {name: groups[column] for name, column in AUDIT_GROUPS.items()}
    values["age"] = cr_bin_age_groups(values["age"])
    return values


def _score_scenario(
    model_name: str,
    scenario: dict[str, Any],
    validation_target: pd.Series,
    validation_probability: np.ndarray,
    test_target: pd.Series,
    test_probability: np.ndarray,
    audit: dict[str, pd.Series],
) -> tuple[dict[str, Any], float]:
    """Return one result row and the validation-selected threshold."""

    selected = cr_analyze_probability_thresholds(
        validation_target, validation_probability
    ).sort_values(
        ["F1-score", "Precision", "Threshold"], ascending=False, kind="stable"
    ).iloc[0]
    threshold = float(selected["Threshold"])
    raw = cr_evaluate_binary_probabilities(
        test_target, test_probability, threshold=threshold
    )
    calibrator = CrPlattCalibrator().fit(validation_probability, validation_target)
    calibrated = cr_evaluate_binary_probabilities(
        test_target, calibrator.transform(test_probability)
    )
    row = {
        "model": model_name,
        "scenario": scenario["scenario"],
        "design": scenario["design"],
        "feature_group": scenario["feature_group"],
        "predictors": len(scenario["columns"]),
        "threshold": threshold,
        "roc_auc": raw["roc_auc"],
        "pr_auc": raw["pr_auc_average_precision"],
        "precision": raw["precision"],
        "recall": raw["recall"],
        "f1_score": raw["f1_score"],
        "brier_raw": raw["brier_score"],
        "calibration_error_raw": raw["expected_calibration_error"],
        "brier_calibrated": calibrated["brier_score"],
        "calibration_error_calibrated": calibrated["expected_calibration_error"],
    }
    flagged = (test_probability >= threshold).astype(int)
    for attribute, values in audit.items():
        gaps = cr_analyze_group_fairness(
            test_target, flagged, values, attribute_name=attribute
        )["disparities"]
        for rate in ("selection_rate", "true_positive_rate", "false_positive_rate"):
            row[f"{attribute}_{rate}_gap"] = gaps[f"{rate}_difference"]
    return row, threshold


def _compare_with_reference(
    model_name: str,
    scenario: dict[str, Any],
    target: pd.Series,
    reference: tuple[np.ndarray, float],
    current: tuple[np.ndarray, float],
    replicates: int,
) -> pd.DataFrame:
    """Bootstrap the change in test metrics against the reference feature set."""

    table = cr_bootstrap_paired_binary_performance(
        target,
        reference[0],
        current[0],
        threshold_a=reference[1],
        threshold_b=current[1],
        model_a_name=scenario["reference"],
        model_b_name=scenario["scenario"],
        n_bootstrap=replicates,
    )
    table = table[table["metric"].isin(["roc_auc", "pr_auc_average_precision", "f1_score"])]
    table = table[
        ["metric", "estimate_a", "estimate_b", "difference_b_minus_a", "lower", "upper"]
    ].set_axis(
        ["metric", "reference_value", "value", "change", "lower", "upper"], axis=1
    )
    for position, key in enumerate(("scenario", "design", "feature_group", "reference")):
        table.insert(position, key, scenario[key])
    table.insert(0, "model", model_name)
    return table


def _sum_to_source_columns(
    values: np.ndarray, names: list[str], columns: list[str], index: pd.Index
) -> pd.DataFrame:
    """Add up the attributions of every encoded column of each source column."""

    by_length = sorted(columns, key=len, reverse=True)

    def source(name: str) -> str:
        name = name.split("__", 1)[1].removeprefix("missingindicator_")
        if name in columns:
            return name
        return next(column for column in by_length if name.startswith(f"{column}_"))

    encoded = pd.DataFrame(values, index=index, columns=[source(name) for name in names])
    return encoded.T.groupby(level=0).sum().T.reindex(columns=columns, fill_value=0.0)


def cr_explain_by_source_column(
    model: Pipeline, rows: pd.DataFrame, background: pd.DataFrame
) -> pd.DataFrame:
    """Return SHAP values for class 1, one column per original feature.

    Tree models are explained in probability units and Logistic Regression in
    log-odds. Comparisons between model types should therefore use ranks.
    """

    import shap

    def dense(data: pd.DataFrame) -> np.ndarray:
        values = model[:-1].transform(data)
        values = values.toarray() if hasattr(values, "toarray") else values
        return np.asarray(values, dtype=float)

    classifier = model[-1]
    reference = dense(background)
    if hasattr(classifier, "coef_"):
        explainer = shap.LinearExplainer(
            classifier, shap.maskers.Independent(reference, max_samples=len(reference))
        )
        values = explainer(dense(rows)).values
    else:
        explainer = shap.TreeExplainer(
            classifier,
            data=reference,
            feature_perturbation="interventional",
            model_output="probability",
        )
        values = np.asarray(explainer.shap_values(dense(rows), check_additivity=False))
    if values.ndim == 3:
        values = values[:, :, list(classifier.classes_).index(1)]
    names = list(model[:-1].get_feature_names_out())
    return _sum_to_source_columns(values, names, list(rows.columns), rows.index)


def _explanation_study(
    trainers: dict[str, Any], train: pd.DataFrame, test: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Compare explanations within each model type and between model types."""

    features = [column for column in train.columns if column != TARGET_COLUMN]
    rows = test[features].sample(EXPLAINED_ROWS, random_state=42)
    background = train[features].sample(EXPLAINED_ROWS, random_state=43)
    runs: dict[str, list[pd.DataFrame]] = {name: [] for name in trainers}
    for state in RESAMPLE_STATES:
        sample, _ = train_test_split(
            train,
            train_size=TRAINING_FRACTION,
            stratify=train[TARGET_COLUMN],
            random_state=state,
        )
        for name, trainer in trainers.items():
            runs[name].append(
                cr_explain_by_source_column(trainer(sample), rows, background)
            )
            print(f"explained {name}, resample {state}", flush=True)

    keep = [
        "mean_spearman_rank_correlation",
        "mean_top_k_jaccard_overlap",
        "mean_attribution_cosine_similarity",
    ]
    within = []
    for name, tables in runs.items():
        summary = cr_compare_explanation_stability(tables)["summary"]
        within.append(
            {"model": name, "refits": len(tables), **{key: summary[key] for key in keep}}
        )
    between = []
    for left, right in combinations(runs, 2):
        pairs = [
            cr_compare_explanation_stability([a, b])["summary"]
            for a, b in zip(runs[left], runs[right])
        ]
        # Cosine similarity is left out because the units differ by model.
        between.append(
            {
                "model_a": left,
                "model_b": right,
                "paired_fits": len(pairs),
                **{key: float(np.mean([pair[key] for pair in pairs])) for key in keep[:2]},
            }
        )

    membership = {
        column: group
        for group, columns in cr_behaviour_groups(features).items()
        for column in columns
    } | {column: "external_scores" for column in EXTERNAL_SCORES}
    importance = []
    for name, tables in runs.items():
        mean = pd.concat([table.abs().mean() for table in tables], axis=1).mean(axis=1)
        importance.append(
            pd.DataFrame(
                {
                    "model": name,
                    "feature": mean.index,
                    "feature_group": [membership.get(c, "application") for c in mean.index],
                    "share_of_total": (mean / mean.sum()).to_numpy(),
                    "rank": mean.rank(ascending=False).to_numpy(),
                }
            ).sort_values("rank")
        )
    return {
        "explanation_stability": pd.DataFrame(within),
        "explanation_agreement": pd.DataFrame(between),
        "explanation_importance": pd.concat(importance, ignore_index=True),
    }


def cr_run_feature_group_study(
    prepared_dir: str | Path = DEFAULT_PREPARED,
    output_dir: str | Path = DEFAULT_OUTPUT,
    *,
    replicates: int = 1000,
) -> dict[str, pd.DataFrame]:
    """Run the study and save its tables. No applicant-level data is saved."""

    prepared = Path(prepared_dir)
    train, validation, test = (
        pd.read_csv(prepared / f"{split}_processed.csv")
        for split in ("train", "validation", "test")
    )
    audit = _audit_values(pd.read_csv(prepared / "test_groups.csv"))
    features = [column for column in train.columns if column != TARGET_COLUMN]
    if set(AUDIT_GROUPS.values()) & set(features):
        raise ValueError("Age and gender must not be predictors.")
    scenarios = cr_feature_scenarios(features)

    settings, settings_table = _choose_lightgbm_settings(train, validation)
    trainers = {
        "Logistic Regression": cr_train_home_credit_logistic_regression,
        "Random Forest": cr_train_home_credit_random_forest,
        "LightGBM": lambda data: cr_train_home_credit_lightgbm(data, settings=settings),
    }

    rows = []
    predictions: dict[tuple[str, str], tuple[np.ndarray, float]] = {}
    for scenario in scenarios:
        columns = scenario["columns"]
        for name, trainer in trainers.items():
            model = trainer(train[[*columns, TARGET_COLUMN]])
            test_probability = _probability(model, test, columns)
            row, threshold = _score_scenario(
                name,
                scenario,
                validation[TARGET_COLUMN],
                _probability(model, validation, columns),
                test[TARGET_COLUMN],
                test_probability,
                audit,
            )
            rows.append(row)
            predictions[name, scenario["scenario"]] = (test_probability, threshold)
            print(f"{scenario['scenario']}, {name}: {row['roc_auc']:.4f}", flush=True)

    target = test[TARGET_COLUMN]
    changes = Parallel(n_jobs=8)(
        delayed(_compare_with_reference)(
            name,
            scenario,
            target,
            predictions[name, scenario["reference"]],
            predictions[name, scenario["scenario"]],
            replicates,
        )
        for scenario in scenarios
        if scenario["reference"]
        for name in trainers
    )

    # What does adding all behavioural data do to the gaps between groups?
    fairness = []
    for name in trainers:
        flagged = [
            (probability >= threshold).astype(int)
            for probability, threshold in (
                predictions[name, "conventional_only"],
                predictions[name, "full"],
            )
        ]
        for attribute, values in audit.items():
            table = cr_bootstrap_paired_group_fairness_difference(
                target,
                flagged[0],
                flagged[1],
                values,
                attribute_name=attribute,
                n_bootstrap=replicates,
            )
            table.insert(0, "comparison", "full_minus_conventional_only")
            table.insert(0, "model", name)
            fairness.append(table)

    results = {
        "lightgbm_settings": settings_table,
        "scenario_metrics": pd.DataFrame(rows),
        "feature_group_changes": pd.concat(changes, ignore_index=True),
        "fairness_gap_changes": pd.concat(fairness, ignore_index=True),
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(destination / f"{name}.csv", index=False)
    explanations = _explanation_study(trainers, train, test)
    for name, table in explanations.items():
        table.to_csv(destination / f"{name}.csv", index=False)
    return results | explanations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prepared-dir", default=str(DEFAULT_PREPARED))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--replicates", type=int, default=1000)
    arguments = parser.parse_args()
    cr_run_feature_group_study(
        arguments.prepared_dir, arguments.output_dir, replicates=arguments.replicates
    )


if __name__ == "__main__":
    main()
