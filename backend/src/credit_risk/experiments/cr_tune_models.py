"""Tune the four credit-risk models on validation applicants only.

Each model tries a fixed random sample of settings on the full feature set.
Settings are scored by validation ROC-AUC; LightGBM and XGBoost also stop
adding trees when validation log loss stops improving. Test applicants are
never used, so the test results of the main study stay a fair check.

The chosen settings are written to ``best_settings.json`` and copied by hand
into ``MODEL_CANDIDATES`` in ``common/cr_models.py``.

Run from the repository root:

    python -m backend.src.credit_risk.experiments.cr_tune_models
"""

import argparse
import json
import time
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from backend.src.credit_risk.common.cr_models import RANDOM_STATE, cr_fit_classifier
from backend.src.credit_risk.experiments.cr_behaviour_ablation import (
    DEFAULT_INPUT_DIR,
    _design,
    cr_load,
)


DEFAULT_OUTPUT_DIR = Path("outputs/credit_risk/home_credit/tuning")
SEARCH_SPACES: dict[str, dict[str, list[Any]]] = {
    "LightGBM": {
        "learning_rate": [0.02],
        "num_leaves": [15, 31, 63],
        "min_child_samples": [50, 100, 300],
        "colsample_bytree": [0.3, 0.5, 0.8],
        "subsample": [0.7, 0.9],
        "reg_lambda": [0.0, 1.0, 10.0],
        "min_split_gain": [0.0, 0.02],
    },
    "XGBoost": {
        "learning_rate": [0.02],
        "max_depth": [4, 5, 6, 7],
        "min_child_weight": [10, 40, 100],
        "colsample_bytree": [0.3, 0.5, 0.8],
        "subsample": [0.7, 0.9],
        "reg_lambda": [1.0, 10.0],
    },
    "Random Forest": {
        "n_estimators": [500],
        "min_samples_leaf": [10, 25, 50, 100],
        "max_features": ["sqrt", 0.1],
        "max_samples": [0.5, 0.8],
    },
    "Logistic Regression": {
        "C": [0.001, 0.003, 0.01, 0.03, 0.1, 1.0],
    },
}
CANDIDATES = {"LightGBM": 16, "XGBoost": 12, "Random Forest": 8, "Logistic Regression": 6}


def cr_candidates(space: dict[str, list[Any]], count: int, seed: int = RANDOM_STATE) -> list[dict]:
    """Draw ``count`` different settings from a grid, the same ones every run."""
    grid = [dict(zip(space, values)) for values in product(*space.values())]
    if count >= len(grid):
        return grid
    chosen = np.random.default_rng(seed).choice(len(grid), size=count, replace=False)
    return [grid[i] for i in sorted(chosen)]


def cr_tune(data: dict[str, Any], models: list[str]) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Score every candidate on validation ROC-AUC; return all results and the best."""
    x, y = data["x"], data["y"]
    rows, best = [], {}
    for name in models:
        design = _design(name, x["train"])
        if design is None:
            x_train, x_valid = x["train"], x["validation"]
        else:
            x_train = np.asarray(design.fit_transform(x["train"]), dtype=np.float32)
            x_valid = np.asarray(design.transform(x["validation"]), dtype=np.float32)
        for number, settings in enumerate(cr_candidates(SEARCH_SPACES[name], CANDIDATES[name])):
            start = time.perf_counter()
            model, used = cr_fit_classifier(
                name, settings, x_train, y["train"], x_valid, y["validation"]
            )
            auc = float(roc_auc_score(y["validation"], model.predict_proba(x_valid)[:, 1]))
            rows.append(
                {
                    "model": name,
                    "candidate": number,
                    "settings": json.dumps(used),
                    "validation_roc_auc": auc,
                    "seconds": round(time.perf_counter() - start, 1),
                }
            )
            print(name, number, round(auc, 4), used, flush=True)
            if name not in best or auc > best[name]["validation_roc_auc"]:
                best[name] = {"settings": used, "validation_roc_auc": auc}
    return pd.DataFrame(rows), best


def main() -> None:
    """Run the search from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--models", nargs="+", default=list(SEARCH_SPACES))
    options = parser.parse_args()
    results, best = cr_tune(cr_load(options.input), options.models)
    options.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(options.output / "tuning_results.csv", index=False)
    (options.output / "best_settings.json").write_text(json.dumps(best, indent=2))
    print(f"Saved to {options.output}")


if __name__ == "__main__":
    main()
