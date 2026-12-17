"""Save the held-out results of the application-only thin-file model.

The applicant form on the dashboard uses this model. Saving its results lets
the dashboard show them without fitting the model first.

Run with: python -m backend.src.credit_risk.experiments.cr_application_model_results
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.src.credit_risk.home_credit.prediction import (
    cr_fit_home_credit_application_model,
)


DEFAULT_PREPARED_DIR = "outputs/credit_risk/home_credit/completion_run/prepared"
DEFAULT_OUTPUT_DIR = "outputs/credit_risk/home_credit/application_model"
METRICS = (
    "threshold",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "pr_auc_average_precision",
    "brier_score",
    "log_loss",
    "expected_calibration_error",
)


def cr_save_application_model_results(
    bundle: dict[str, Any], output_dir: str | Path
) -> dict[str, pd.DataFrame]:
    """Write metrics, group results, risk levels, and calibration bins as CSV files."""

    rows = []
    for sample, metrics in (
        ("All test applicants", bundle["test_metrics"]),
        ("No linked credit history", bundle["no_history_metrics"]),
    ):
        if metrics is None:
            continue
        # Rows of the confusion matrix are actual outcomes; the second row is
        # recorded payment difficulty.
        matrix = np.asarray(metrics["confusion_matrix"])
        rows.append(
            {
                "sample": sample,
                "applicants": int(matrix.sum()),
                "recorded_difficulty": int(matrix[1].sum()),
                **{name: metrics[name] for name in METRICS},
            }
        )
    tables = {
        "metrics": pd.DataFrame(rows),
        "group_rates": pd.concat(
            [result["group_metrics"] for result in bundle["fairness_results"].values()],
            ignore_index=True,
        ),
        "group_gaps": pd.concat(
            [
                result["disparity_confidence_intervals"]
                for result in bundle["fairness_uncertainty"].values()
            ],
            ignore_index=True,
        ),
        "risk_levels": bundle["risk_levels"],
        "calibration_bins": pd.DataFrame(bundle["test_metrics"]["calibration_bins"]),
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(destination / f"{name}.csv", index=False)
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    tables = cr_save_application_model_results(
        cr_fit_home_credit_application_model(args.prepared_dir), args.output_dir
    )
    for name, table in tables.items():
        print(f"\n{name}")
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
