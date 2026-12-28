"""Save the held-out results of the two Home page assessment models.

The Home page form uses an application-only model and a model with past
behaviour. Saving their results lets the page show them without fitting.

Run with: python -m backend.src.credit_risk.experiments.cr_form_model_results
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.src.credit_risk.home_credit.prediction import cr_risk_level


DATASETS = {
    "home_credit_2024": (
        "data/credit_risk/home_credit_2024/processed",
        "outputs/credit_risk/home_credit_2024/form_models",
    ),
    "home_credit": (
        "outputs/credit_risk/home_credit/completion_run/prepared",
        "outputs/credit_risk/home_credit/form_models",
    ),
}


def _fit(dataset: str, prepared_dir: str, include_behaviour: bool) -> dict[str, Any]:
    if dataset == "home_credit_2024":
        from backend.src.credit_risk.home_credit_2024.prediction import cr24_fit_form_model

        return cr24_fit_form_model(prepared_dir, include_behaviour=include_behaviour, refits=0)
    from backend.src.credit_risk.home_credit.prediction import cr_fit_home_credit_form_model

    return cr_fit_home_credit_form_model(prepared_dir, include_behaviour=include_behaviour, refits=0)
METRICS = (
    "precision",
    "recall",
    "roc_auc",
    "pr_auc_average_precision",
    "brier_score",
    "expected_calibration_error",
)
LEVELS = ["Lower", "Average", "Higher"]


def cr_save_form_model_results(
    without: dict[str, Any], with_behaviour: dict[str, Any], output_dir: str | Path
) -> dict[str, pd.DataFrame]:
    """Write metrics, risk levels, calibration bins, and level changes as CSV files."""

    cutoff = without["threshold"]
    metrics, levels, bins = [], [], []
    for bundle in (without, with_behaviour):
        for borrower_type, result in bundle["metrics_by_type"].items():
            matrix = np.asarray(result["confusion_matrix"])
            metrics.append(
                {
                    "model": bundle["name"],
                    "borrower_type": borrower_type,
                    "applicants": int(matrix.sum()),
                    "recorded_difficulty": int(matrix[1].sum()),
                    "higher_risk_cutoff": cutoff,
                    **{name: result[name] for name in METRICS},
                }
            )
            bins.append(
                pd.DataFrame(result["calibration_bins"]).assign(
                    model=bundle["name"], borrower_type=borrower_type
                )
            )
        levels.append(
            bundle["risk_levels_by_type"].assign(model=bundle["name"], higher_risk_cutoff=cutoff)
        )

    # How the level changes when past behaviour is added, on the same applicants.
    target = without["test_target"]
    if not np.array_equal(target, with_behaviour["test_target"]):
        raise ValueError("The two models were not scored on the same applicants.")
    frame = pd.DataFrame(
        {
            "borrower_type": np.where(without["test_thin_file"], "Thin-file", "With bureau record"),
            "level_without": [cr_risk_level(p, cutoff) for p in without["test_probability"]],
            "level_with": [cr_risk_level(p, cutoff) for p in with_behaviour["test_probability"]],
            "target": target,
        }
    )
    changes = (
        frame.groupby(["borrower_type", "level_without", "level_with"])["target"]
        .agg(applicants="size", recorded_difficulty="sum")
        .reset_index()
    )
    changes["difficulty_rate"] = changes["recorded_difficulty"] / changes["applicants"]
    tables = {
        "metrics": pd.DataFrame(metrics),
        "risk_levels": pd.concat(levels, ignore_index=True),
        "calibration_bins": pd.concat(bins, ignore_index=True),
        "level_changes": changes,
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(destination / f"{name}.csv", index=False)
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="home_credit_2024")
    parser.add_argument("--prepared-dir")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    prepared_dir = args.prepared_dir or DATASETS[args.dataset][0]
    tables = cr_save_form_model_results(
        _fit(args.dataset, prepared_dir, include_behaviour=False),
        _fit(args.dataset, prepared_dir, include_behaviour=True),
        args.output_dir or DATASETS[args.dataset][1],
    )
    for name, table in tables.items():
        print(f"\n{name}")
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
