"""Tune the four credit-risk models on validation applicants only.

Each model tries a fixed random sample of settings on the full feature set.
Settings are scored by validation ROC-AUC; LightGBM and XGBoost also stop
adding trees when validation log loss stops improving. Test applicants are
never used, so the test results of the main study stay a fair check.

The chosen settings are written to ``best_settings.json`` and copied by hand
into ``MODEL_CANDIDATES`` in ``common/cr_models.py``.

Run from the repository root:

    python -m backend.src.credit_risk.experiments.cr_tune_models

The default is Home Credit 2024; ``--dataset home_credit`` tunes on 2018.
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
    DATASETS,
    _design,
    cr_load,
    cr_load_2024,
)


# The study's datasets; tuning results go next to each study's outputs.
TUNING_DIRS = {name: output.parent / "tuning" for name, (_, output) in DATASETS.items()}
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


def cr_tune(
    data: dict[str, Any], models: list[str], output: Path | None = None
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Score every candidate on validation ROC-AUC; return all results and the best.

    With ``output``, each result is saved to ``tuning_results.csv`` as soon as
    it is done, and candidates already in that file are skipped, so a stopped
    run continues where it stopped.
    """
    x, y = data["x"], data["y"]
    rows, best = [], {}
    saved = output / "tuning_results.csv" if output is not None else None
    if saved is not None and saved.is_file():
        rows = pd.read_csv(saved).to_dict("records")
        for row in rows:
            if row["model"] in models and (
                row["model"] not in best
                or row["validation_roc_auc"] > best[row["model"]]["validation_roc_auc"]
            ):
                best[row["model"]] = {
                    "settings": json.loads(row["settings"]),
                    "validation_roc_auc": row["validation_roc_auc"],
                }
    done = {(row["model"], row["candidate"]) for row in rows}
    for name in models:
        todo = [
            (number, settings)
            for number, settings in enumerate(cr_candidates(SEARCH_SPACES[name], CANDIDATES[name]))
            if (name, number) not in done
        ]
        if not todo:
            continue
        design = _design(name, x["train"])
        if design is None:
            x_train, x_valid = x["train"], x["validation"]
        else:
            x_train = np.asarray(design.fit_transform(x["train"]), dtype=np.float32)
            x_valid = np.asarray(design.transform(x["validation"]), dtype=np.float32)
        for number, settings in todo:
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
            if saved is not None:
                pd.DataFrame(rows).to_csv(saved, index=False)
            if name not in best or auc > best[name]["validation_roc_auc"]:
                best[name] = {"settings": used, "validation_roc_auc": auc}
    return pd.DataFrame(rows), best


def main() -> None:
    """Run the search from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=list(DATASETS), default="home_credit_2024")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models", nargs="+", default=list(SEARCH_SPACES))
    options = parser.parse_args()
    options.input = options.input or DATASETS[options.dataset][0]
    options.output = options.output or TUNING_DIRS[options.dataset]
    data = (
        cr_load_2024(options.input)
        if options.dataset == "home_credit_2024"
        else cr_load(options.input)
    )
    options.output.mkdir(parents=True, exist_ok=True)
    results, best = cr_tune(data, options.models, options.output)
    results.to_csv(options.output / "tuning_results.csv", index=False)
    (options.output / "best_settings.json").write_text(json.dumps(best, indent=2))
    print(f"Saved to {options.output}")


if __name__ == "__main__":
    main()
