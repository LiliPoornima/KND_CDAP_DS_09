"""How many local loans does a lender need when entering a new country?

Uses the split and models of ``cr_country_transfer``. Run from the repository
root:

    python -m backend.src.credit_risk.experiments.cr_local_adaptation

Strategies, all tested on the same held-out loans of the target country:

- ``transfer_only``: trained and calibrated on the other countries.
- ``recalibrated``: the same model, with probabilities corrected on local loans.
- ``local_only`` and ``local_only_logistic``: trained on the local loans alone.
- ``combined``: other countries plus local loans, with equal total weight.
- ``full_local``: every local development loan, as the reference.
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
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
    cr_evaluate_binary_probabilities,
)
from backend.src.credit_risk.common.cr_models import (
    RANDOM_STATE,
    CrPlattCalibrator,
    cr_create_model,
)
from backend.src.credit_risk.common.cr_neutral_features import (
    cr_load_gni_per_capita,
)
from backend.src.credit_risk.experiments.cr_country_transfer import (
    cr_split_by_borrower,
)


DEFAULT_OUTPUT_DIR = Path("outputs/credit_risk/bondora/local_adaptation")
LOCAL_SIZES = [500, 1_000, 2_000, 5_000, 10_000]
REPEATS = 5
CALIBRATION_SHARE = 0.2
# One fixed setting each, so small samples are not also spent on tuning.
MODEL_SETTINGS: dict[str, dict[str, Any]] = {
    "LightGBM": {"num_leaves": 31},
    "Logistic Regression": {"C": 0.1},
}
METRICS = [
    "roc_auc",
    "brier_score",
    "expected_calibration_error",
    "thin_file_false_positive_rate",
    "has_history_false_positive_rate",
    "thin_file_gap",
]


def cr_draw_local_loans(
    borrower_id: pd.Series, *, random_state: int
) -> pd.Index:
    """Order loans by randomly shuffled borrower.

    Taking the first n gives nested samples, so a larger sample always
    contains the smaller one.
    """

    generator = np.random.default_rng(random_state)
    borrowers = borrower_id.unique()
    order = pd.Series(generator.permutation(len(borrowers)), index=borrowers)
    return borrower_id.map(order).sort_values(kind="stable").index


def cr_hold_out_borrowers(
    borrower_id: pd.Series, *, random_state: int
) -> tuple[pd.Index, pd.Index]:
    """Split loans into fitting and calibration rows without shared borrowers."""

    splitter = GroupShuffleSplit(
        1, test_size=CALIBRATION_SHARE, random_state=random_state
    )
    fit, calibrate = next(splitter.split(borrower_id, groups=borrower_id))
    return borrower_id.index[fit], borrower_id.index[calibrate]


def cr_calibrate_without_reversal(
    probability: np.ndarray, target: pd.Series, new_probability: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Calibrate new probabilities and report whether the fallback was used.

    On a few hundred loans the fitted Platt slope can be negative by chance,
    which would rank risky borrowers as safe. The fallback then only shifts
    the average to the observed default rate and keeps the ranking.
    """

    calibrator = CrPlattCalibrator().fit(probability, target)
    if float(calibrator.model_.coef_[0, 0]) > 0:
        return calibrator.transform(new_probability), False
    scores = logit(np.clip(probability, 1e-6, 1 - 1e-6))
    rate = float(np.mean(target))
    shift = brentq(lambda value: expit(scores + value).mean() - rate, -30, 30)
    new_scores = logit(np.clip(new_probability, 1e-6, 1 - 1e-6))
    return expit(new_scores + shift), True


def cr_score_adaptation(
    truth: pd.Series, probability: np.ndarray, cut_off: float, history: pd.Series
) -> dict[str, float]:
    """Return performance, calibration, and the thin-file false-flag gap.

    The cut-off is the default rate of the adaptation loans. For calibrated
    probabilities this maximises balanced accuracy and needs no tuning.
    """

    scores = cr_evaluate_binary_probabilities(truth, probability, threshold=cut_off)
    flagged = pd.Series(probability >= cut_off, index=truth.index)
    repaid = truth == 0
    thin = float(flagged[repaid & (history == "Thin-file")].mean())
    known = float(flagged[repaid & (history == "Has history")].mean())
    return {
        "roc_auc": scores["roc_auc"],
        "brier_score": scores["brier_score"],
        "expected_calibration_error": scores["expected_calibration_error"],
        "thin_file_false_positive_rate": thin,
        "has_history_false_positive_rate": known,
        "thin_file_gap": thin - known,
    }


def cr_run_local_adaptation(
    prepared: dict[str, Any],
    *,
    local_sizes: list[int] | None = None,
    repeats: int = REPEATS,
) -> pd.DataFrame:
    """Score every strategy for each country, local sample size, and repeat."""

    features, target = prepared["features"], prepared["target"]
    country = prepared["context"]["country"]
    borrower = prepared["context"]["borrower_id"]
    history = prepared["groups"]["credit_history"]
    partition = cr_split_by_borrower(borrower)
    rows: list[dict[str, Any]] = []

    def fit(name: str, index: pd.Index, weights: np.ndarray | None = None) -> Any:
        model = cr_create_model(name, MODEL_SETTINGS[name])
        return model.fit(
            features.loc[index], target[index], classifier__sample_weight=weights
        )

    def raw(model: Any, index: pd.Index) -> np.ndarray:
        return model.predict_proba(features.loc[index])[:, 1]

    for code in STUDY_COUNTRIES:
        local, held_out = country == code, partition == "test"
        test = features.index[local & held_out]
        pool = borrower[local & ~held_out]
        source_fit = features.index[~local & (partition == "train")]
        source_calibrate = features.index[~local & (partition == "validation")]

        def record(
            strategy: str,
            size: int,
            repeat: int,
            model: Any,
            calibrate_on: pd.Index,
            reference: pd.Index,
        ) -> None:
            probability, level_only = cr_calibrate_without_reversal(
                raw(model, calibrate_on), target[calibrate_on], raw(model, test)
            )
            scores = cr_score_adaptation(
                target[test],
                probability,
                float(target[reference].mean()),
                history[test],
            )
            rows.append(
                {
                    "country": code,
                    "strategy": strategy,
                    "local_loans": size,
                    "repeat": repeat,
                    "level_only_calibration": level_only,
                    **scores,
                }
            )

        transferred = fit("LightGBM", source_fit)
        record(
            "transfer_only", 0, 0, transferred, source_calibrate, source_calibrate
        )
        everything, check = cr_hold_out_borrowers(pool, random_state=RANDOM_STATE)
        record(
            "full_local", len(pool), 0, fit("LightGBM", everything), check, pool.index
        )

        for repeat in range(repeats):
            seed = RANDOM_STATE + repeat
            ordered = cr_draw_local_loans(pool, random_state=seed)
            for size in local_sizes or LOCAL_SIZES:
                if size > len(ordered):
                    raise ValueError(f"{code} has fewer than {size} local loans.")
                sample = ordered[:size]
                train, calibrate = cr_hold_out_borrowers(
                    borrower[sample], random_state=seed
                )
                combined = source_fit.append(train)
                weights = np.ones(len(combined))
                weights[len(source_fit):] = len(source_fit) / len(train)
                models = {
                    "local_only": fit("LightGBM", train),
                    "local_only_logistic": fit("Logistic Regression", train),
                    "combined": fit("LightGBM", combined, weights),
                }
                record("recalibrated", size, repeat, transferred, sample, sample)
                for strategy, model in models.items():
                    record(strategy, size, repeat, model, calibrate, sample)
            print(f"{code}: repeat {repeat + 1} of {repeats} done", flush=True)
    return pd.DataFrame(rows)


def cr_summarise_adaptation(results: pd.DataFrame) -> pd.DataFrame:
    """Return the mean and spread over repeated local samples."""

    grouped = results.groupby(["country", "strategy", "local_loans"])[METRICS]
    summary = grouped.agg(["mean", "std"])
    summary.columns = [f"{metric}_{part}" for metric, part in summary.columns]
    summary.insert(0, "repeats", grouped.size())
    summary["level_only_calibration_runs"] = results.groupby(
        ["country", "strategy", "local_loans"]
    )["level_only_calibration"].sum()
    return summary.reset_index()


def main() -> None:
    """Run the local adaptation experiment from the command line."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--gni", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    options = parser.parse_args()
    gni_path = options.gni or cr_find_gni_file(DEFAULT_GNI_DIR)

    prepared = cr_prepare_bondora_dataset(
        cr_load_bondora_data(options.data), cr_load_gni_per_capita(gni_path)
    )
    results = cr_run_local_adaptation(prepared)
    options.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(options.output / "adaptation_runs.csv", index=False)
    cr_summarise_adaptation(results).to_csv(
        options.output / "adaptation_summary.csv", index=False
    )
    print(f"\nSaved to {options.output}")


if __name__ == "__main__":
    main()
