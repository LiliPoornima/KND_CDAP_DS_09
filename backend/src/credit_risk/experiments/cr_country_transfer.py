"""Experiments 1 and 2: home-country benchmark and unseen-country test.

Run from the repository root (about 10 to 20 minutes):

    python -m backend.src.credit_risk.experiments.cr_country_transfer
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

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
from backend.src.credit_risk.common.cr_evaluation import (
    cr_analyze_probability_thresholds,
    cr_bootstrap_paired_binary_performance,
    cr_evaluate_binary_probabilities,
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


DEFAULT_OUTPUT_DIR = Path("outputs/credit_risk/bondora/country_transfer")
HOME, UNSEEN = "home_country", "unseen_country"
METRIC_COLUMNS = [
    "roc_auc",
    "pr_auc_average_precision",
    "brier_score",
    "expected_calibration_error",
    "log_loss",
    "f1_score",
    "precision",
    "recall",
    "accuracy",
]


def cr_split_by_borrower(
    borrower_id: pd.Series,
    *,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> pd.Series:
    """Assign train/validation/test so no borrower is in two partitions.

    The split covers all countries at once, so a person who borrowed in two
    countries also stays in a single partition.
    """

    def split(index: np.ndarray, share: float) -> tuple[np.ndarray, np.ndarray]:
        splitter = GroupShuffleSplit(1, test_size=share, random_state=random_state)
        keep, held = next(splitter.split(index, groups=borrower_id.iloc[index]))
        return index[keep], index[held]

    development, test = split(np.arange(len(borrower_id)), test_size)
    _, validation = split(development, validation_size / (1 - test_size))
    partition = pd.Series("train", index=borrower_id.index)
    partition.iloc[validation] = "validation"
    partition.iloc[test] = "test"
    return partition


def cr_select_training_countries(scenario: str, target_country: str) -> list[str]:
    """Return the countries a model may learn from in one scenario."""

    if target_country not in STUDY_COUNTRIES:
        raise ValueError(f"Unknown country '{target_country}'.")
    if scenario == HOME:
        return [target_country]
    if scenario == UNSEEN:
        return [code for code in STUDY_COUNTRIES if code != target_country]
    raise ValueError(f"Unknown scenario '{scenario}'.")


def cr_run_country_transfer(
    prepared: dict[str, Any],
    *,
    model_names: list[str] | None = None,
    n_bootstrap: int = 1000,
) -> dict[str, pd.DataFrame]:
    """Score every target country with home-trained and unseen-country models.

    Both scenarios are evaluated on the same held-out applicants. Training,
    setting choice, calibration, and the F1 threshold use only the scenario's
    own training countries.
    """

    features, target = prepared["features"], prepared["target"]
    country = prepared["context"]["country"]
    partition = cr_split_by_borrower(prepared["context"]["borrower_id"])

    metric_rows: list[dict[str, Any]] = []
    comparisons: list[pd.DataFrame] = []
    predictions: list[pd.DataFrame] = []
    for code in STUDY_COUNTRIES:
        test = (country == code) & (partition == "test")
        truth = target[test]
        for name in model_names or MODEL_NAMES:
            results: dict[str, tuple[np.ndarray, float]] = {}
            for scenario in (HOME, UNSEEN):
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
                thresholds = cr_analyze_probability_thresholds(
                    target[validation], fitted["validation_probability"]
                )
                threshold = float(
                    thresholds.loc[thresholds["F1-score"].idxmax(), "Threshold"]
                )
                probability = cr_predict_default_probability(fitted, features[test])
                scores = cr_evaluate_binary_probabilities(
                    truth, probability, threshold=threshold
                )
                base_rate = float(target[train].mean())
                metric_rows.append(
                    {
                        "country": code,
                        "model": name,
                        "scenario": scenario,
                        "training_countries": "+".join(
                            cr_select_training_countries(scenario, code)
                        ),
                        "training_loans": int(train.sum()),
                        "test_loans": int(test.sum()),
                        "test_default_rate": float(truth.mean()),
                        "mean_predicted_probability": float(probability.mean()),
                        "base_rate_brier": float(((truth - base_rate) ** 2).mean()),
                        "threshold": threshold,
                        "settings": json.dumps(fitted["settings"]),
                        **{metric: scores[metric] for metric in METRIC_COLUMNS},
                    }
                )
                results[scenario] = (probability, threshold)
                predictions.append(
                    pd.DataFrame(
                        {
                            "row": truth.index,
                            "country": code,
                            "model": name,
                            "scenario": scenario,
                            "target": truth.to_numpy(),
                            "probability": probability,
                        }
                    )
                )
                print(
                    f"{code} | {name} | {scenario}: "
                    f"ROC-AUC {scores['roc_auc']:.3f}, Brier "
                    f"{scores['brier_score']:.3f}",
                    flush=True,
                )
            comparison = cr_bootstrap_paired_binary_performance(
                truth,
                results[HOME][0],
                results[UNSEEN][0],
                threshold_a=results[HOME][1],
                threshold_b=results[UNSEEN][1],
                model_a_name=HOME,
                model_b_name=UNSEEN,
                n_bootstrap=n_bootstrap,
            )
            comparison.insert(0, "model", name)
            comparison.insert(0, "country", code)
            comparisons.append(comparison)

    return {
        "transfer_metrics": pd.DataFrame(metric_rows),
        "transfer_differences": pd.concat(comparisons, ignore_index=True),
        "test_predictions": pd.concat(predictions, ignore_index=True),
    }


def main() -> None:
    """Run Experiments 1 and 2 from the command line."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--gni", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    options = parser.parse_args()

    gni_path = options.gni or cr_find_gni_file(DEFAULT_GNI_DIR)
    prepared = cr_prepare_bondora_dataset(
        cr_load_bondora_data(options.data), cr_load_gni_per_capita(gni_path)
    )
    results = cr_run_country_transfer(prepared)
    options.output.mkdir(parents=True, exist_ok=True)
    for name in ("transfer_metrics", "transfer_differences"):
        results[name].to_csv(options.output / f"{name}.csv", index=False)
    # Borrower-level scores stay in the git-ignored data folder.
    private = options.data.parent.parent / "processed"
    private.mkdir(parents=True, exist_ok=True)
    results["test_predictions"].to_csv(private / "test_predictions.csv", index=False)
    print(f"\nSaved to {options.output}")


if __name__ == "__main__":
    main()
