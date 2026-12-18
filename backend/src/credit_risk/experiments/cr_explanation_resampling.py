"""Compare SHAP stability within a country with stability across countries.

Refits the home-country LightGBM model on five 70% samples of borrowers. Run
from the repository root:

    python -m backend.src.credit_risk.experiments.cr_explanation_resampling
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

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
from backend.src.credit_risk.common.cr_models import RANDOM_STATE, cr_fit_calibrated_model
from backend.src.credit_risk.common.cr_neutral_features import cr_load_gni_per_capita
from backend.src.credit_risk.experiments.cr_country_transfer import (
    HOME,
    UNSEEN,
    cr_select_training_countries,
    cr_split_by_borrower,
)
from backend.src.credit_risk.experiments.cr_transfer_fairness_shap import (
    cr_explain_tree_model,
)


DEFAULT_OUTPUT_DIR = Path("outputs/credit_risk/bondora/explanation_resampling")


def cr_reversals(a: pd.DataFrame, b: pd.DataFrame, limit: float = 0.2) -> int:
    """Count features with opposite directions, both at least ``limit``."""
    x, y = a["direction"], b["direction"]
    return int(((x * y < 0) & (x.abs() >= limit) & (y.abs() >= limit)).sum())


def cr_run(prepared: dict, repeats: int = 5) -> pd.DataFrame:
    """Return pairwise agreement between refits, and with the unseen model."""
    features, target = prepared["features"], prepared["target"]
    country, borrower = prepared["context"]["country"], prepared["context"]["borrower_id"]
    partition = cr_split_by_borrower(borrower)
    rows = []
    for code in STUDY_COUNTRIES:
        test = (country == code) & (partition == "test")
        explained = features[test].sample(2_000, random_state=RANDOM_STATE)
        runs = {HOME: [], UNSEEN: []}
        for scenario in runs:
            allowed = country.isin(cr_select_training_countries(scenario, code))
            pool, valid = allowed & (partition == "train"), allowed & (partition == "validation")
            people = borrower[pool].drop_duplicates()
            for seed in range(repeats):
                chosen = borrower.isin(people.sample(frac=0.7, random_state=seed))
                fitted = cr_fit_calibrated_model(
                    "LightGBM", features[pool & chosen], target[pool & chosen],
                    features[valid], target[valid],
                )
                runs[scenario].append(
                    cr_explain_tree_model(fitted, explained).set_index("feature").sort_index()
                )
        pairs = [("within home", a, b) for a, b in combinations(runs[HOME], 2)]
        pairs += [("home against unseen", a, b) for a in runs[HOME] for b in runs[UNSEEN]]
        for kind, a, b in pairs:
            rows.append(
                {
                    "country": code, "comparison": kind,
                    "rank_correlation": a["mean_absolute_shap"].corr(
                        b["mean_absolute_shap"], method="spearman"
                    ),
                    "reversals": cr_reversals(a, b),
                }
            )
        print(code, flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    """Run the analysis from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--gni", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    options = parser.parse_args()
    gni = options.gni or cr_find_gni_file(DEFAULT_GNI_DIR)
    table = cr_run(
        cr_prepare_bondora_dataset(cr_load_bondora_data(options.data), cr_load_gni_per_capita(gni))
    )
    options.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(options.output / "explanation_agreement.csv", index=False)
    print(table.groupby(["country", "comparison"]).mean().round(3))


if __name__ == "__main__":
    main()
