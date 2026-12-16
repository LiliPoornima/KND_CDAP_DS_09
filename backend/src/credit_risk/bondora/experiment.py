"""Test whether Bondora credit models work in a country they never saw.

Run from the repository root:

    python -m backend.src.credit_risk.bondora.experiment

Add ``--models baseline`` to repeat the first run with the Home Credit models.
"""

import argparse
from pathlib import Path
from typing import Any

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
    TARGET_COLUMN,
    cr_prepare_bondora_dataset,
)
from backend.src.credit_risk.bondora.training import IMPROVED_MODELS
from backend.src.credit_risk.common.cr_evaluation import (
    cr_bootstrap_paired_binary_performance,
)
from backend.src.credit_risk.common.cr_neutral_features import (
    cr_load_gni_per_capita,
)
from backend.src.credit_risk.home_credit.experiment import (
    cr_run_home_credit_baselines,
)


DEFAULT_OUTPUT_DIRS = {
    "improved": Path("outputs/credit_risk/bondora/transfer_improved"),
    "baseline": Path("outputs/credit_risk/bondora/transfer"),
}
RANDOM_STATE = 42
# The shared default grid stops at 0.50, below Spain's 54% default rate.
THRESHOLDS = [round(step * 0.05, 2) for step in range(1, 20)]
# Best F1 flagged nearly every Spanish borrower, so the improved models balance
# the error rates of both classes instead, on a finer grid.
MODEL_OPTIONS: dict[str, dict[str, Any]] = {
    "baseline": {"thresholds": THRESHOLDS},
    "improved": {
        "thresholds": [round(step * 0.01, 2) for step in range(1, 100)],
        "model_trainers": IMPROVED_MODELS,
        "threshold_metric": "Balanced accuracy",
    },
}
AUDIT_GROUPS = ["credit_history", "age", "gender"]
# Under half of Spanish loans have a known gender (see the audit report).
GENDER_UNUSABLE_COUNTRIES = {"ESP"}


def cr_split_bondora_by_borrower(
    prepared: dict[str, Any], *, random_state: int = RANDOM_STATE
) -> pd.Series:
    """Label each loan train, validation, or test (about 60/20/20).

    All loans of one borrower share a partition, so a model is never tested
    on a person it was trained on.
    """

    borrower = prepared["context"]["borrower_id"]
    partition = pd.Series("train", index=borrower.index, name="partition")
    # Second share is 25% of the remaining 80%, which is 20% overall.
    for name, share in (("test", 0.20), ("validation", 0.25)):
        remaining = borrower[partition == "train"]
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=share, random_state=random_state
        )
        _, chosen = next(splitter.split(remaining, groups=remaining))
        partition.loc[remaining.index[chosen]] = name
    return partition


def cr_select_transfer_data(
    prepared: dict[str, Any], partition: pd.Series, country: str, setup: str
) -> dict[str, pd.DataFrame]:
    """Return the three datasets for one target country and setup.

    ``local`` learns from the target country and ``transfer`` from the other
    countries. Both are tested on the same loans from the target country.
    """

    if setup not in {"local", "transfer"}:
        raise ValueError("setup must be 'local' or 'transfer'.")
    in_country = prepared["context"]["country"] == country
    source = in_country if setup == "local" else ~in_country
    data = prepared["features"].assign(**{TARGET_COLUMN: prepared["target"]})
    return {
        "train": data.loc[source & (partition == "train")],
        "validation": data.loc[source & (partition == "validation")],
        "test": data.loc[in_country & (partition == "test")],
    }


def cr_run_bondora_transfer(
    prepared: dict[str, Any],
    output_dir: str | Path,
    *,
    models: str = "improved",
) -> dict[str, pd.DataFrame]:
    """Compare local and transferred models in every study country."""

    destination = Path(output_dir)
    partition = cr_split_bondora_by_borrower(prepared)
    comparisons, intervals = [], []

    for country in STUDY_COUNTRIES:
        attributes = [
            name
            for name in AUDIT_GROUPS
            if not (name == "gender" and country in GENDER_UNUSABLE_COUNTRIES)
        ]
        scores: dict[str, dict[str, Any]] = {}
        for setup in ("local", "transfer"):
            print(f"Running {country} {setup} ...", flush=True)
            data = cr_select_transfer_data(prepared, partition, country, setup)
            test = data["test"]
            result = cr_run_home_credit_baselines(
                data["train"],
                data["validation"],
                test,
                target_column=TARGET_COLUMN,
                test_groups=prepared["groups"].loc[test.index, attributes],
                output_dir=destination / f"{country.lower()}_{setup}",
                **MODEL_OPTIONS[models],
            )
            predictors = test.drop(columns=TARGET_COLUMN)
            scores[setup] = {
                name: model.predict_proba(predictors)[:, 1]
                for name, model in result["models"].items()
            }
            table = result["comparison"].reset_index()
            table.insert(0, "Country", country)
            table.insert(1, "Setup", setup)
            for name, rows in data.items():
                table[f"{name.title()} loans"] = len(rows)
            table["Test default rate"] = test[TARGET_COLUMN].mean()
            comparisons.append(table)

        local, transfer = comparisons[-2], comparisons[-1]
        for model_name in scores["local"]:
            paired = cr_bootstrap_paired_binary_performance(
                test[TARGET_COLUMN],
                scores["local"][model_name],
                scores["transfer"][model_name],
                threshold_a=_selected_threshold(local, model_name),
                threshold_b=_selected_threshold(transfer, model_name),
                model_a_name="local",
                model_b_name="transfer",
                random_state=RANDOM_STATE,
            )
            paired.insert(0, "country", country)
            paired.insert(1, "model", model_name)
            intervals.append(paired)

    output = {
        "comparison": pd.concat(comparisons, ignore_index=True),
        "paired_intervals": pd.concat(intervals, ignore_index=True),
    }
    output["comparison"].to_csv(destination / "transfer_comparison.csv", index=False)
    output["paired_intervals"].to_csv(
        destination / "transfer_paired_confidence_intervals.csv", index=False
    )
    return output


def _selected_threshold(table: pd.DataFrame, model_name: str) -> float:
    row = table.loc[table["Model"] == model_name].iloc[0]
    return float(row["Validation-selected threshold"])


def main() -> None:
    """Run the transfer experiment from the command line."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--gni", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--models", choices=list(MODEL_OPTIONS), default="improved")
    options = parser.parse_args()
    destination = options.output or DEFAULT_OUTPUT_DIRS[options.models]
    gni_path = options.gni or cr_find_gni_file(DEFAULT_GNI_DIR)

    prepared = cr_prepare_bondora_dataset(
        cr_load_bondora_data(options.data), cr_load_gni_per_capita(gni_path)
    )
    output = cr_run_bondora_transfer(prepared, destination, models=options.models)
    columns = [
        "Country",
        "Setup",
        "Model",
        "Test loans",
        "Test default rate",
        "Validation-selected threshold",
        "Test ROC-AUC",
        "Test F1-score",
        "Test expected calibration error",
    ]
    print(output["comparison"][columns].to_string(index=False))
    print(f"\nSaved to {destination}")


if __name__ == "__main__":
    main()
