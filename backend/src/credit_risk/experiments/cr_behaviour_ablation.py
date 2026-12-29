"""Test what each behavioural data type adds, on every evaluation dimension.

This is the main Component 1 experiment. It answers:

1. Which behavioural data types improve default prediction for thin-file
   borrowers, and is this different from other borrowers?
2. How does each type change calibration and fairness?
3. How does each type change the SHAP explanations, and do they stay stable?

A thin-file borrower is an applicant with no credit bureau record.

The main dataset is Home Credit 2024 (``--dataset home_credit_2024``, built
by ``home_credit_2024.data_loader``), split by time. The earlier Home Credit
dataset can still be run with ``--dataset home_credit``.

Every feature set uses the same saved split, no class weights, Platt
calibration fitted on validation rows, and the same share of flagged
applicants, so that group gaps differ because of the features and not
because of the cut-off. Age and gender are used for the audit only.

Run from the repository root:

    python -m backend.src.credit_risk.experiments.cr_behaviour_ablation
"""

import argparse
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.src.credit_risk.common.cr_models import (
    MODEL_CANDIDATES,
    MODEL_NAMES,
    RANDOM_STATE,
    CrPlattCalibrator,
    CrWinsorizer,
    cr_create_model,
    cr_fit_classifier,
)
from backend.src.credit_risk.fairness.cr_fairness import cr_bin_age_groups
from backend.src.credit_risk.home_credit.prediction import APPLICATION_FEATURES
from backend.src.credit_risk.home_credit_2024 import data_loader as hc24


TARGET = "TARGET"
DEFAULT_INPUT_DIR = Path("outputs/credit_risk/home_credit/completion_run/prepared")
DEFAULT_OUTPUT_DIR = Path("outputs/credit_risk/home_credit/behaviour_ablation")
DATASETS = {
    "home_credit_2024": (hc24.PROCESSED_DIR, Path("outputs/credit_risk/home_credit_2024/behaviour_ablation")),
    "home_credit": (DEFAULT_INPUT_DIR, DEFAULT_OUTPUT_DIR),
}
BEHAVIOUR_PREFIXES = {
    "credit bureau records": "BUREAU_",
    "previous applications": "PREVIOUS_",
    "instalment payments": "INSTALLMENT_",
    "point-of-sale and cash loans": "POS_CASH_",
    "credit card use": "CREDIT_CARD_",
}
MAIN_MODEL = "LightGBM"
# All four models are compared on these sets; LightGBM runs on every set.
COMPARED_SETS = ["application only", "conventional", "full"]
FLAGGED_SHARE = 0.30
AGE_BANDS = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
GENDERS = ["F", "M"]
MIN_GROUP_ROWS = 30
EXPLAINED_PER_TYPE = 1_000
BORROWER_TYPES = {True: "thin-file", False: "with bureau record"}


def cr_behaviour_groups(
    columns: list[str], prefixes: dict[str, str] = BEHAVIOUR_PREFIXES
) -> dict[str, list[str]]:
    """Map each behavioural data type to its columns."""
    groups = {
        name: [c for c in columns if c.startswith(prefix)]
        for name, prefix in prefixes.items()
    }
    empty = [name for name, group in groups.items() if not group]
    if empty:
        raise ValueError(f"No columns found for data types: {empty}")
    return groups


def cr_feature_sets(
    columns: list[str],
    prefixes: dict[str, str] = BEHAVIOUR_PREFIXES,
    application: list[str] = APPLICATION_FEATURES,
) -> dict[str, list[str]]:
    """Application only, conventional, full, and one type added or removed."""
    groups = cr_behaviour_groups(columns, prefixes)
    behaviour = {c for group in groups.values() for c in group}
    conventional = [c for c in columns if c not in behaviour]
    sets = {
        "application only": [c for c in columns if c in application],
        "conventional": conventional,
        "full": list(columns),
    }
    for name, group in groups.items():
        sets[f"conventional + {name}"] = conventional + group
        sets[f"without {name}"] = [c for c in columns if c not in group]
    return sets


def cr_reference(scenario: str) -> str | None:
    """Return the feature set a scenario is compared with."""
    if scenario.startswith("conventional + ") or scenario == "application only":
        return "conventional"
    if scenario.startswith("without ") or scenario == "conventional":
        return "full"
    return None


def cr_data_type(scenario: str) -> str:
    """Return the behavioural data type a scenario adds or removes."""
    for prefix in ("conventional + ", "without "):
        if scenario.startswith(prefix):
            return scenario.removeprefix(prefix)
    return ""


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
    """Choose settings by validation ROC-AUC, then calibrate. No class weights.

    LightGBM and XGBoost stop adding trees when validation log loss stops
    improving, so each feature set gets its own number of trees.
    """
    design = _design(name, train)
    if design is not None:
        x_train = np.asarray(design.fit_transform(train), dtype=np.float32)
        x_valid = np.asarray(design.transform(valid), dtype=np.float32)
    else:
        x_train, x_valid = train, valid
    best: dict[str, Any] = {"auc": -1.0}
    for settings in MODEL_CANDIDATES[name]:
        model, used = cr_fit_classifier(name, settings, x_train, y_train, x_valid, y_valid)
        raw = model.predict_proba(x_valid)[:, 1]
        auc = roc_auc_score(y_valid, raw)
        if auc > best["auc"]:
            best = {"auc": auc, "model": model, "raw": raw, "settings": used}
    best["design"] = design
    best["calibrator"] = CrPlattCalibrator().fit(best["raw"], y_valid)
    probability = best["calibrator"].transform(best["raw"])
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
    if positive == 0 or positive == len(y):
        return np.nan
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


def _rates(flag: np.ndarray, groups: np.ndarray, rows: np.ndarray, size: int) -> np.ndarray:
    """Flagged share per group among ``rows``; groups that are too small are NaN.

    A group index below 0 means unknown, and those rows are left out.
    """
    rows = rows & (groups >= 0)
    groups = np.maximum(groups, 0)
    counts = np.bincount(groups[rows], minlength=size)[:size]
    flagged = np.bincount(groups[rows], flag[rows], minlength=size)[:size]
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = flagged / counts
    rates[counts < MIN_GROUP_ROWS] = np.nan
    return rates


def _gap(rates: np.ndarray) -> float:
    shown = rates[~np.isnan(rates)]
    return float(shown.max() - shown.min()) if len(shown) >= 2 else np.nan


def cr_measures(
    y: np.ndarray, p: np.ndarray, flag: np.ndarray, groups: dict[str, np.ndarray]
) -> dict[str, float]:
    """All evaluation dimensions for one set of test rows.

    ``groups`` holds ``thin`` (bool), ``age`` (band index) and ``gender``
    (0 women, 1 men, -1 other). Gaps are the largest minus the smallest group
    rate, among groups with at least 30 rows.
    """
    thin, age, gender = groups["thin"], groups["age"], groups["gender"]
    good, bad = y == 0, y == 1
    known = gender >= 0  # unknown gender is left out of the gender gaps
    out: dict[str, float] = {
        "roc_auc": _auc(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": _ece(y, p),
        "flagged_share": float(flag.mean()),
        "fpr": float(flag[good].mean()),
        "tpr": float(flag[bad].mean()),
    }
    for is_thin, label in ((True, "thin_file"), (False, "with_record")):
        rows = thin == is_thin
        out[f"roc_auc_{label}"] = _auc(y[rows], p[rows])
        out[f"brier_{label}"] = float(np.mean((p[rows] - y[rows]) ** 2))
        out[f"ece_{label}"] = _ece(y[rows], p[rows])
        out[f"bias_{label}"] = float((p[rows] - y[rows]).mean())
        out[f"fpr_{label}"] = float(flag[good & rows].mean())
        out[f"tpr_{label}"] = float(flag[bad & rows].mean())
    out["thin_file_fpr_gap"] = out["fpr_thin_file"] - out["fpr_with_record"]
    out["thin_file_tpr_gap"] = out["tpr_thin_file"] - out["tpr_with_record"]
    for scope, rows in (("", np.ones(len(y), bool)), ("_thin_file", thin)):
        for rate, outcome in (("fpr", good), ("tpr", bad)):
            out[f"age_{rate}_gap{scope}"] = _gap(_rates(flag, age, outcome & rows, 6))
            out[f"gender_{rate}_gap{scope}"] = _gap(
                _rates(flag, np.where(known, gender, 0), outcome & rows & known, 2)
            )
    return out


def cr_group_rates(
    y: np.ndarray, p: np.ndarray, flag: np.ndarray, groups: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Rates for every audited group, overall and within thin-file borrowers."""
    labels = {
        "borrower type": np.where(groups["thin"], "thin-file", "with bureau record"),
        "age": np.where(
            groups["age"] >= 0, np.array(AGE_BANDS)[np.maximum(groups["age"], 0)], ""
        ),
        "gender": np.where(
            groups["gender"] >= 0, np.array(GENDERS)[np.maximum(groups["gender"], 0)], ""
        ),
    }
    rows = []
    for attribute, values in labels.items():
        scopes = [("all", np.ones(len(y), bool))]
        if attribute != "borrower type":
            scopes.append(("thin-file", groups["thin"]))
        for scope, inside in scopes:
            for group in pd.unique(values[inside & (values != "")]):
                member = inside & (values == group)
                rows.append(
                    {
                        "attribute": attribute,
                        "scope": scope,
                        "group": group,
                        "applicants": int(member.sum()),
                        "outcome_rate": float(y[member].mean()),
                        "mean_predicted": float(p[member].mean()),
                        "flagged_share": float(flag[member].mean()),
                        "false_positive_rate": float(flag[member & (y == 0)].mean()),
                        "true_positive_rate": float(flag[member & (y == 1)].mean()),
                        "enough_rows": bool(
                            min((member & (y == 0)).sum(), (member & (y == 1)).sum())
                            >= MIN_GROUP_ROWS
                        ),
                    }
                )
    return pd.DataFrame(rows)


def cr_calibration_bins(y: np.ndarray, p: np.ndarray, thin: np.ndarray) -> pd.DataFrame:
    """Predicted against actual rate in ten bins, by borrower type."""
    rows = []
    for is_thin, label in BORROWER_TYPES.items():
        inside = thin == is_thin
        bins = np.minimum((p[inside] * 10).astype(int), 9)
        for number in range(10):
            member = bins == number
            if member.any():
                rows.append(
                    {
                        "borrower_type": label,
                        "bin": number,
                        "applicants": int(member.sum()),
                        "mean_predicted": float(p[inside][member].mean()),
                        "observed_rate": float(y[inside][member].mean()),
                    }
                )
    return pd.DataFrame(rows)


def _stability_pairs(runs: list[np.ndarray]) -> pd.DataFrame:
    importance = [np.abs(r).mean(axis=0) for r in runs]
    pairs = []
    for a, b in combinations(range(len(runs)), 2):
        top = [set(np.argsort(-importance[i])[:10]) for i in (a, b)]
        pairs.append(
            {
                "run_a": a,
                "run_b": b,
                "rank_correlation": float(
                    np.corrcoef(rankdata(importance[a]), rankdata(importance[b]))[0, 1]
                ),
                "top_10_overlap": len(top[0] & top[1]) / len(top[0] | top[1]),
                "cosine_similarity": float(
                    (runs[a] * runs[b]).sum()
                    / np.linalg.norm(runs[a])
                    / np.linalg.norm(runs[b])
                ),
            }
        )
    return pd.DataFrame(pairs)


def cr_stability(
    train: pd.DataFrame,
    y_train: np.ndarray,
    explained: pd.DataFrame,
    explained_thin: np.ndarray,
    settings: dict[str, Any],
    repeats: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit on stratified 70% samples and compare SHAP values pairwise.

    SHAP values are LightGBM's exact tree contributions in log-odds. Each
    borrower type is compared on its own explained applicants.
    """
    runs = []
    for seed in range(repeats):
        rows, _ = train_test_split(
            np.arange(len(train)), train_size=0.7, stratify=y_train, random_state=seed
        )
        model = cr_create_model(MAIN_MODEL, settings)[-1]
        model.fit(train.iloc[rows], y_train[rows])
        runs.append(model.predict(explained, pred_contrib=True)[:, :-1])
    pairs, importance = [], []
    for is_thin, label in BORROWER_TYPES.items():
        part = [run[explained_thin == is_thin] for run in runs]
        pairs.append(_stability_pairs(part).assign(borrower_type=label))
        mean = np.mean([np.abs(run).mean(axis=0) for run in part], axis=0)
        importance.append(
            pd.DataFrame(
                {
                    "borrower_type": label,
                    "feature": list(train.columns),
                    "mean_absolute_shap": mean,
                    "share_of_total": mean / mean.sum(),
                }
            )
        )
    return pd.concat(pairs), pd.concat(importance)


def cr_load(folder: Path) -> dict[str, Any]:
    """Load the saved splits and the audit groups kept out of the models."""
    frames = {
        s: pd.read_csv(folder / f"{s}_processed.csv")
        for s in ("train", "validation", "test")
    }
    targets = {s: f.pop(TARGET).to_numpy() for s, f in frames.items()}
    for column in list(frames["train"]):
        if not pd.api.types.is_numeric_dtype(frames["train"][column]):
            levels = sorted(frames["train"][column].dropna().unique())
            for frame in frames.values():
                frame[column] = pd.Categorical(frame[column], categories=levels)
    audit = pd.read_csv(folder / "test_groups.csv")
    if len(audit) != len(frames["test"]):
        raise ValueError("Test groups do not align with the test split.")
    ages = cr_bin_age_groups(audit["AGE_YEARS"])
    groups = {
        "thin": (frames["test"]["BUREAU_PRIOR_CREDIT_COUNT"].fillna(0) == 0).to_numpy(),
        "age": np.array([AGE_BANDS.index(a) for a in ages]),
        "gender": audit["CODE_GENDER"].map({"F": 0, "M": 1}).fillna(-1).astype(int).to_numpy(),
    }
    return {"x": frames, "y": targets, "groups": groups}


def cr_load_2024(folder: Path, train_share: float = 1.0) -> dict[str, Any]:
    """Load the Home Credit 2024 splits built by ``home_credit_2024.data_loader``.

    ``train_share`` below 1 keeps a stratified random share of the training
    rows, to save time; validation and test rows are always kept whole.
    """
    frames, targets, audit = {}, {}, {}
    for split in ("train", "validation", "test"):
        frame = pd.read_parquet(folder / f"{split}.parquet")
        groups = pd.read_parquet(folder / f"{split}_groups.parquet")
        if not frame["case_id"].equals(groups["case_id"]):
            raise ValueError(f"The {split} groups do not align with the {split} split.")
        if split == "train" and train_share < 1:
            keep, _ = train_test_split(
                np.arange(len(frame)), train_size=train_share,
                stratify=frame[TARGET], random_state=RANDOM_STATE,
            )
            keep = np.sort(keep)
            frame, groups = frame.iloc[keep].reset_index(drop=True), groups.iloc[keep].reset_index(drop=True)
        targets[split] = frame.pop(TARGET).to_numpy()
        frames[split] = frame.drop(columns="case_id")
        audit[split] = groups
    for column in list(frames["train"]):
        if not pd.api.types.is_numeric_dtype(frames["train"][column]):
            levels = sorted(frames["train"][column].dropna().unique())
            for frame in frames.values():
                frame[column] = pd.Categorical(frame[column], categories=levels)
    test = audit["test"]
    ages = pd.Series(cr_bin_age_groups(test["AGE_YEARS"]), dtype=object)
    groups = {
        "thin": test["THIN_FILE"].to_numpy(dtype=bool),
        "age": np.array([AGE_BANDS.index(a) if a in AGE_BANDS else -1 for a in ages]),
        "gender": test["CODE_GENDER"].map({"F": 0, "M": 1}).fillna(-1).astype(int).to_numpy(),
    }
    return {
        "x": frames,
        "y": targets,
        "groups": groups,
        "prefixes": hc24.DATA_TYPE_PREFIXES,
        "application": hc24.APPLICATION_ONLY,
    }


def _bootstrap(job, y, p, flag, groups, strata, n_bootstrap) -> pd.DataFrame:
    """Same resamples for every job (same seed), so differences are paired."""
    rng = np.random.default_rng(RANDOM_STATE)
    draws = []
    for _ in range(n_bootstrap):
        index = np.concatenate([rng.choice(s, len(s)) for s in strata])
        draws.append(
            cr_measures(
                y[index], p[index], flag[index], {k: v[index] for k, v in groups.items()}
            )
        )
    return pd.DataFrame(draws)


def cr_jobs(sets: dict[str, list[str]]) -> list[tuple[str, str]]:
    """Every model and feature set to fit."""
    jobs = [(MAIN_MODEL, s) for s in sets]
    return jobs + [(m, s) for m in MODEL_NAMES if m != MAIN_MODEL for s in COMPARED_SETS]


def cr_contrasts(jobs: list[tuple[str, str]]) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    """Pairs to compare: each set against its reference, and each model against LightGBM."""
    contrasts = []
    for model, scenario in jobs:
        reference = cr_reference(scenario)
        if reference is not None:
            contrasts.append(((model, scenario), (model, reference)))
    contrasts += [((m, "full"), (m, "conventional")) for m in MODEL_NAMES]
    contrasts += [((m, "full"), (MAIN_MODEL, "full")) for m in MODEL_NAMES if m != MAIN_MODEL]
    return contrasts


def cr_run(
    data: dict[str, Any], n_bootstrap: int = 1_000, stability_repeats: int = 5
) -> dict[str, pd.DataFrame]:
    """Run every scenario, then bootstrap each change against its reference."""
    x, y = data["x"], data["y"]
    truth, groups = y["test"], data["groups"]
    thin = groups["thin"]
    sets = cr_feature_sets(
        list(x["train"]),
        data.get("prefixes", BEHAVIOUR_PREFIXES),
        data.get("application", APPLICATION_FEATURES),
    )
    jobs = cr_jobs(sets)

    # Explain the same applicants every time: some of each borrower type.
    sampled = [
        x["test"].index[thin == is_thin].to_series().sample(
            min(EXPLAINED_PER_TYPE, int((thin == is_thin).sum())), random_state=RANDOM_STATE
        )
        for is_thin in (True, False)
    ]
    explained_index = np.concatenate([s.to_numpy() for s in sampled])
    explained, explained_thin = x["test"].loc[explained_index], thin[explained_index]

    predictions, rows, group_rows, bins, stability, importances = {}, [], [], [], [], []
    for name, scenario in jobs:
        columns = sets[scenario]
        fitted = cr_fit(
            name, x["train"][columns], y["train"], x["validation"][columns], y["validation"]
        )
        p = cr_predict(fitted, x["test"][columns])
        flag = (p >= fitted["threshold"]).astype(float)
        predictions[name, scenario] = (p, flag)
        label = {"model": name, "scenario": scenario, "data_type": cr_data_type(scenario)}
        rows.append(
            {
                **label,
                "features": len(columns),
                "settings": str(fitted["settings"]),
                "threshold": fitted["threshold"],
                **cr_measures(truth, p, flag, groups),
                "pr_auc": average_precision_score(truth, p),
                "pr_auc_thin_file": average_precision_score(truth[thin], p[thin]),
                "pr_auc_with_record": average_precision_score(truth[~thin], p[~thin]),
            }
        )
        group_rows.append(cr_group_rates(truth, p, flag, groups).assign(**label))
        bins.append(cr_calibration_bins(truth, p, thin).assign(**label))
        print(name, scenario, round(rows[-1]["roc_auc"], 4), flush=True)
        if name == MAIN_MODEL and stability_repeats:
            pairs, importance = cr_stability(
                x["train"][columns],
                y["train"],
                explained[columns],
                explained_thin,
                fitted["settings"],
                stability_repeats,
            )
            stability.append(pairs.assign(**label))
            importances.append(importance.assign(**label))
    metrics = pd.DataFrame(rows)

    strata = [np.flatnonzero((truth == t) & (thin == g)) for t in (0, 1) for g in (False, True)]
    tables = dict(
        zip(
            jobs,
            Parallel(n_jobs=8)(
                delayed(_bootstrap)(job, truth, *predictions[job], groups, strata, n_bootstrap)
                for job in jobs
            ),
        )
    )
    points = metrics.set_index(["model", "scenario"])
    intervals, differences = [], []
    for job, table in tables.items():
        for measure in table:
            low, high = table[measure].quantile([0.025, 0.975])
            intervals.append(
                {"model": job[0], "scenario": job[1], "measure": measure,
                 "estimate": points.loc[job, measure], "lower": low, "upper": high}
            )
    for a, b in cr_contrasts(jobs):
        gap = tables[a] - tables[b]
        for measure in gap:
            low, high = gap[measure].quantile([0.025, 0.975])
            differences.append(
                {"model": a[0], "scenario": a[1], "data_type": cr_data_type(a[1]),
                 "reference_model": b[0], "reference": b[1], "measure": measure,
                 "difference": points.loc[a, measure] - points.loc[b, measure],
                 "lower": low, "upper": high}
            )
    return {
        "metrics": metrics,
        "intervals": pd.DataFrame(intervals),
        "paired_differences": pd.DataFrame(differences),
        "fairness_by_group": pd.concat(group_rows, ignore_index=True),
        "calibration_by_group": pd.concat(bins, ignore_index=True),
        "explanation_stability": pd.concat(stability) if stability else pd.DataFrame(),
        "shap_importance": pd.concat(importances) if importances else pd.DataFrame(),
    }


def main() -> None:
    """Run the analysis from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=list(DATASETS), default="home_credit_2024")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--bootstrap", type=int, default=1_000)
    parser.add_argument(
        "--train-share", type=float, default=1.0,
        help="Home Credit 2024 only: share of training rows to use, to save time.",
    )
    options = parser.parse_args()
    default_input, default_output = DATASETS[options.dataset]
    options.input = options.input or default_input
    options.output = options.output or default_output
    data = (
        cr_load_2024(options.input, options.train_share)
        if options.dataset == "home_credit_2024"
        else cr_load(options.input)
    )
    results = cr_run(data, n_bootstrap=options.bootstrap)
    options.output.mkdir(parents=True, exist_ok=True)
    for old in options.output.glob("*.csv"):
        old.unlink()
    for name, table in results.items():
        table.to_csv(options.output / f"{name}.csv", index=False)
    print(f"Saved to {options.output}")


if __name__ == "__main__":
    main()
