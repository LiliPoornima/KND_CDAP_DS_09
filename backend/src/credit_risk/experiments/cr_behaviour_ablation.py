"""Test what each behavioural feature group adds, on every evaluation dimension.

Every feature set uses the same split, models, calibration and threshold rule.
Reads the saved Home Credit splits. Run from the repository root:

    python -m backend.src.credit_risk.experiments.cr_behaviour_ablation
"""

import argparse
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.src.credit_risk.common.cr_models import (
    MODEL_CANDIDATES,
    RANDOM_STATE,
    CrPlattCalibrator,
    CrWinsorizer,
    cr_create_model,
)
from backend.src.credit_risk.fairness.cr_fairness import cr_bin_age_groups
from backend.src.credit_risk.home_credit.prediction import APPLICATION_FEATURES


TARGET = "TARGET"
DEFAULT_INPUT_DIR = Path("outputs/credit_risk/home_credit/completion_run/prepared")
DEFAULT_OUTPUT_DIR = Path("outputs/credit_risk/home_credit/behaviour_ablation")
BEHAVIOUR_PREFIXES = {
    "credit bureau records": "BUREAU_",
    "previous applications": "PREVIOUS_",
    "instalment payments": "INSTALLMENT_",
    "point-of-sale and cash loans": "POS_CASH_",
    "credit card use": "CREDIT_CARD_",
}
MAIN_MODEL = "LightGBM"
FLAGGED_SHARE = 0.30
BASELINES = ["Logistic Regression", "Random Forest"]


def cr_behaviour_groups(columns: list[str]) -> dict[str, list[str]]:
    """Map each behavioural group to its columns."""
    return {
        name: [c for c in columns if c.startswith(prefix)]
        for name, prefix in BEHAVIOUR_PREFIXES.items()
    }


def cr_feature_sets(columns: list[str]) -> dict[str, list[str]]:
    """Application only, conventional, full, and full minus one group."""
    groups = cr_behaviour_groups(columns)
    behaviour = {c for group in groups.values() for c in group}
    sets = {
        "application only": [c for c in columns if c in APPLICATION_FEATURES],
        "conventional": [c for c in columns if c not in behaviour],
        "full": list(columns),
    }
    for name, group in groups.items():
        sets[f"without {name}"] = [c for c in columns if c not in group]
    return sets


def _design(name: str, frame: pd.DataFrame) -> Any:
    """Encode inputs for one model type; LightGBM reads categories directly."""
    if name == MAIN_MODEL:
        return None
    categories = list(frame.select_dtypes("category"))
    numbers = [c for c in frame if c not in categories]
    steps: list[Any] = [
        ("limit", CrWinsorizer()),
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if name == "Logistic Regression":
        steps.append(("scale", StandardScaler()))
    encoder = OneHotEncoder(
        handle_unknown="ignore", min_frequency=20, sparse_output=False, dtype=np.float32
    )
    return ColumnTransformer(
        [("numbers", Pipeline(steps), numbers), ("categories", encoder, categories)]
    )


def cr_fit(name: str, train, y_train, valid, y_valid) -> dict[str, Any]:
    """Choose settings by validation ROC-AUC, then calibrate. No class weights."""
    design = _design(name, train)
    if design is not None:
        x_train = np.asarray(design.fit_transform(train), dtype=np.float32)
        x_valid = np.asarray(design.transform(valid), dtype=np.float32)
    else:
        x_train, x_valid = train, valid
    best: dict[str, Any] = {"auc": -1.0}
    for settings in MODEL_CANDIDATES[name]:
        model = cr_create_model(name, settings)[-1].fit(x_train, y_train)
        raw = model.predict_proba(x_valid)[:, 1]
        auc = roc_auc_score(y_valid, raw)
        if auc > best["auc"]:
            best = {"auc": auc, "model": model, "raw": raw, "settings": settings}
    best["design"] = design
    best["calibrator"] = CrPlattCalibrator().fit(best["raw"], y_valid)
    probability = best["calibrator"].transform(best["raw"])
    # One flagged share for every feature set, so that group gaps differ because
    # of the features and not because of the cut-off.
    best["threshold"] = float(np.quantile(probability, 1 - FLAGGED_SHARE))
    return best


def cr_predict(fitted: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    """Return calibrated probabilities."""
    x = frame
    if fitted["design"] is not None:
        x = np.asarray(fitted["design"].transform(frame), dtype=np.float32)
    return fitted["calibrator"].transform(fitted["model"].predict_proba(x)[:, 1])


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    positive = y.sum()
    ranks = rankdata(p)
    return float(
        (ranks[y == 1].sum() - positive * (positive + 1) / 2)
        / (positive * (len(y) - positive))
    )


def _ece(y: np.ndarray, p: np.ndarray) -> float:
    bins = np.minimum((p * 10).astype(int), 9)
    return float(
        np.abs(np.bincount(bins, p, 10) - np.bincount(bins, y, 10)).sum() / len(y)
    )


def cr_measures(y, p, flag, thin, age) -> dict[str, float]:
    """All dimensions for one set of test rows."""
    good, bad = y == 0, y == 1
    out = {
        "roc_auc": _auc(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": _ece(y, p),
        "roc_auc_thin_file": _auc(y[thin], p[thin]),
        "roc_auc_with_record": _auc(y[~thin], p[~thin]),
        "fpr_thin_file": float(flag[good & thin].mean()),
        "fpr_with_record": float(flag[good & ~thin].mean()),
        "flagged_share": float(flag.mean()),
        "tpr": float(flag[bad].mean()),
        "tpr_thin_file": float(flag[bad & thin].mean()),
        "tpr_with_record": float(flag[bad & ~thin].mean()),
        "bias_thin_file": float((p[thin] - y[thin]).mean()),
        "bias_with_record": float((p[~thin] - y[~thin]).mean()),
    }
    out["thin_file_fpr_gap"] = out["fpr_thin_file"] - out["fpr_with_record"]
    counts = np.bincount(age[good], minlength=6)
    rates = np.bincount(age[good], flag[good], 6) / counts
    out["age_fpr_gap"] = float(rates.max() - rates.min())
    return out


def cr_stability(
    features: list[str], train, y_train, explained, settings, repeats: int = 5
) -> tuple[pd.DataFrame, np.ndarray]:
    """Refit on stratified 70% samples and compare SHAP values pairwise."""
    runs = []
    for seed in range(repeats):
        rows, _ = train_test_split(
            np.arange(len(train)), train_size=0.7, stratify=y_train, random_state=seed
        )
        model = cr_create_model(MAIN_MODEL, settings)[-1]
        model.fit(train.iloc[rows], y_train[rows])
        runs.append(model.predict(explained, pred_contrib=True)[:, :-1])
    importance = [np.abs(r).mean(axis=0) for r in runs]
    pairs = []
    for a, b in combinations(range(repeats), 2):
        top = [set(np.argsort(-importance[i])[:10]) for i in (a, b)]
        pairs.append(
            {
                "rank_correlation": np.corrcoef(
                    rankdata(importance[a]), rankdata(importance[b])
                )[0, 1],
                "top_10_overlap": len(top[0] & top[1]) / len(top[0] | top[1]),
                "cosine_similarity": float(
                    (runs[a] * runs[b]).sum()
                    / np.linalg.norm(runs[a])
                    / np.linalg.norm(runs[b])
                ),
            }
        )
    return pd.DataFrame(pairs), np.mean(importance, axis=0)


def cr_load(folder: Path) -> dict[str, Any]:
    """Load the saved splits and the audit groups kept out of the models."""
    frames = {s: pd.read_csv(folder / f"{s}_processed.csv") for s in ("train", "validation", "test")}
    targets = {s: f.pop(TARGET).to_numpy() for s, f in frames.items()}
    for column in list(frames["train"]):
        if not pd.api.types.is_numeric_dtype(frames["train"][column]):
            levels = sorted(frames["train"][column].dropna().unique())
            for frame in frames.values():
                frame[column] = pd.Categorical(frame[column], categories=levels)
    ages = cr_bin_age_groups(pd.read_csv(folder / "test_groups.csv")["AGE_YEARS"])
    bands = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    age = np.array([bands.index(a) for a in ages])
    thin = (frames["test"]["BUREAU_PRIOR_CREDIT_COUNT"].fillna(0) == 0).to_numpy()
    return {"x": frames, "y": targets, "age": age, "thin": thin}


def cr_run(
    data: dict[str, Any], n_bootstrap: int = 1_000, stability_repeats: int = 5
) -> dict[str, pd.DataFrame]:
    """Run every scenario and bootstrap differences from the full feature set."""
    x, y = data["x"], data["y"]
    truth, thin, age = y["test"], data["thin"], data["age"]
    sets = cr_feature_sets(list(x["train"]))
    jobs = [(MAIN_MODEL, s) for s in sets]
    jobs += [(m, s) for m in BASELINES for s in ("conventional", "full")]
    explained = x["test"].sample(2_000, random_state=RANDOM_STATE)
    predictions, rows, stability, importances = {}, [], [], []
    for name, scenario in jobs:
        columns = sets[scenario]
        fitted = cr_fit(
            name, x["train"][columns], y["train"], x["validation"][columns], y["validation"]
        )
        p = cr_predict(fitted, x["test"][columns])
        flag = (p >= fitted["threshold"]).astype(float)
        predictions[name, scenario] = (p, flag)
        rows.append(
            {
                "model": name, "scenario": scenario, "features": len(columns),
                "settings": str(fitted["settings"]), "threshold": fitted["threshold"],
                **cr_measures(truth, p, flag, thin, age),
                "pr_auc": average_precision_score(truth, p),
            }
        )
        print(rows[-1]["model"], scenario, round(rows[-1]["roc_auc"], 4), flush=True)
        if name == MAIN_MODEL and stability_repeats:
            pairs, importance = cr_stability(
                columns, x["train"][columns], y["train"], explained[columns], fitted["settings"], stability_repeats
            )
            stability.append(pairs.assign(scenario=scenario))
            importances.append(
                pd.DataFrame({"scenario": scenario, "feature": columns, "mean_absolute_shap": importance})
            )
    metrics = pd.DataFrame(rows)

    rng = np.random.default_rng(RANDOM_STATE)
    strata = [np.flatnonzero((truth == t) & (thin == g)) for t in (0, 1) for g in (False, True)]
    draws: dict[Any, list[dict[str, float]]] = {job: [] for job in jobs}
    for _ in range(n_bootstrap):
        index = np.concatenate([rng.choice(s, len(s)) for s in strata])
        for job in jobs:
            p, flag = predictions[job]
            draws[job].append(
                cr_measures(truth[index], p[index], flag[index], thin[index], age[index])
            )
    tables = {job: pd.DataFrame(d) for job, d in draws.items()}
    points = metrics.set_index(["model", "scenario"])
    contrasts = [((m, s), (m, "full")) for m, s in jobs if s != "full"]
    contrasts += [((MAIN_MODEL, s), (MAIN_MODEL, "conventional")) for s in ("application only",)]
    contrasts += [((m, "full"), (MAIN_MODEL, "full")) for m in BASELINES]
    intervals, differences = [], []
    for job, table in tables.items():
        for measure in table:
            low, high = table[measure].quantile([0.025, 0.975])
            intervals.append(
                {"model": job[0], "scenario": job[1], "measure": measure,
                 "estimate": points.loc[job, measure], "lower": low, "upper": high}
            )
    for a, b in contrasts:
        gap = tables[a] - tables[b]
        for measure in gap:
            low, high = gap[measure].quantile([0.025, 0.975])
            differences.append(
                {"a": " | ".join(a), "b": " | ".join(b), "measure": measure,
                 "difference": points.loc[a, measure] - points.loc[b, measure],
                 "lower": low, "upper": high}
            )
    return {
        "metrics": metrics,
        "intervals": pd.DataFrame(intervals),
        "paired_differences": pd.DataFrame(differences),
        "predictions": pd.DataFrame(
            {f"{m} | {s}": p for (m, s), (p, _) in predictions.items()}
        ),
        "explanation_stability": pd.concat(stability) if stability else pd.DataFrame(),
        "shap_importance": pd.concat(importances) if importances else pd.DataFrame(),
    }


def main() -> None:
    """Run the analysis from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    options = parser.parse_args()
    results = cr_run(cr_load(options.input))
    options.output.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(options.output / f"{name}.csv", index=False)
    print(f"Saved to {options.output}")


if __name__ == "__main__":
    main()
