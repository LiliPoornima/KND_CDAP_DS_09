"""The four credit-risk models, with shared preprocessing and calibration.

Every model receives the same inputs and uses settings tuned on validation
applicants. No class weights are used, because they distort probabilities.
"""

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


RANDOM_STATE = 42
MODEL_NAMES = ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM"]
# Chosen by experiments/cr_tune_models.py on validation ROC-AUC of Home Credit
# 2024 (December 2026); all candidates and scores are in
# outputs/credit_risk/home_credit_2024/tuning/. The 2018 tuning is in
# outputs/credit_risk/home_credit/tuning/.
# LightGBM and XGBoost choose their number of trees by early stopping.
MODEL_CANDIDATES: dict[str, list[dict[str, Any]]] = {
    "Logistic Regression": [{"C": 0.01}],
    "Random Forest": [
        {"n_estimators": 500, "min_samples_leaf": 25, "max_features": 0.1, "max_samples": 0.8}
    ],
    "XGBoost": [
        {
            "learning_rate": 0.02,
            "max_depth": 6,
            "min_child_weight": 10,
            "colsample_bytree": 0.3,
            "subsample": 0.9,
            "reg_lambda": 10.0,
        }
    ],
    "LightGBM": [
        {
            "learning_rate": 0.02,
            "num_leaves": 31,
            "min_child_samples": 50,
            "colsample_bytree": 0.8,
            "subsample": 0.7,
            "reg_lambda": 10.0,
            "min_split_gain": 0.0,
        }
    ],
}


class CrWinsorizer(BaseEstimator, TransformerMixin):
    """Limit each feature to quantiles learned from the training rows.

    A few borrowers report incomes or debts in the millions. Missing values
    pass through unchanged for the imputer.
    """

    def __init__(self, lower: float = 0.005, upper: float = 0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, features: pd.DataFrame, target: Any = None) -> "CrWinsorizer":
        values = np.asarray(features, dtype=float)
        self.lower_limits_ = np.nanquantile(values, self.lower, axis=0)
        self.upper_limits_ = np.nanquantile(values, self.upper, axis=0)
        self.n_features_in_ = values.shape[1]
        self.feature_names_in_ = np.asarray(features.columns, dtype=object)
        return self

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        values = np.asarray(features[list(self.feature_names_in_)], dtype=float)
        return np.clip(values, self.lower_limits_, self.upper_limits_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return self.feature_names_in_


DEFAULTS: dict[str, dict[str, Any]] = {
    "Logistic Regression": {"max_iter": 1000},
    "Random Forest": {
        "n_estimators": 200,
        "max_features": "sqrt",
        "max_samples": 0.5,
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
    },
    "XGBoost": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 20,
        "tree_method": "hist",
        "eval_metric": "logloss",
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
    },
    "LightGBM": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "min_child_samples": 100,
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
        "verbose": -1,
    },
}
BOOSTED = ("XGBoost", "LightGBM")
# Most trees a boosted model may grow; early stopping on validation picks fewer.
MAX_TREES = 5_000
EARLY_STOPPING_ROUNDS = 200


def cr_create_classifier(name: str, settings: dict[str, Any]) -> Any:
    """Return one unfitted classifier; ``settings`` override the defaults."""

    if name not in DEFAULTS:
        raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}.")
    options = {**DEFAULTS[name], **settings}
    if name == "Logistic Regression":
        return LogisticRegression(**options)
    if name == "Random Forest":
        return RandomForestClassifier(**options)
    if name == "XGBoost":
        return XGBClassifier(**options)
    return LGBMClassifier(**options)


def cr_fit_classifier(
    name: str,
    settings: dict[str, Any],
    x_train: Any,
    y_train: Any,
    x_valid: Any = None,
    y_valid: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Fit a classifier and return it with the settings it ended up using.

    With validation rows, a boosted model grows up to ``MAX_TREES`` trees
    and stops when validation log loss has not improved for
    ``EARLY_STOPPING_ROUNDS`` trees. The returned settings then hold the
    number of trees kept, so a refit without validation rows grows as many.
    """

    if name not in BOOSTED or x_valid is None:
        return cr_create_classifier(name, settings).fit(x_train, y_train), dict(settings)
    if name == "XGBoost":
        model = cr_create_classifier(
            name,
            {**settings, "n_estimators": MAX_TREES,
             "early_stopping_rounds": EARLY_STOPPING_ROUNDS},
        )
        model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False)
        trees = int(model.best_iteration) + 1
    else:
        from lightgbm import early_stopping

        model = cr_create_classifier(name, {**settings, "n_estimators": MAX_TREES})
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_valid, y_valid)],
            callbacks=[early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        trees = int(model.best_iteration_)
    # Both libraries predict, and give SHAP values, with the kept trees only.
    return model, {**settings, "n_estimators": max(trees, 1)}


def cr_create_model(name: str, settings: dict[str, Any]) -> Pipeline:
    """Return one unfitted model pipeline."""

    classifier = cr_create_classifier(name, settings)
    steps: list[tuple[str, Any]] = [
        ("winsorize", CrWinsorizer()),
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if name == "Logistic Regression":
        steps.append(("scale", StandardScaler()))
    return Pipeline([*steps, ("classifier", classifier)])


def _log_odds(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


class CrPlattCalibrator:
    """Logistic (Platt) recalibration of predicted probabilities."""

    def fit(self, probability: np.ndarray, target: Any) -> "CrPlattCalibrator":
        self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(
            _log_odds(np.asarray(probability, dtype=float)), np.asarray(target)
        )
        return self

    def transform(self, probability: np.ndarray) -> np.ndarray:
        values = _log_odds(np.asarray(probability, dtype=float))
        return self.model_.predict_proba(values)[:, 1]


def cr_fit_calibrated_model(
    name: str,
    train_features: pd.DataFrame,
    train_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
) -> dict[str, Any]:
    """Pick settings by validation ROC-AUC, then calibrate on validation rows."""

    best: dict[str, Any] | None = None
    for settings in MODEL_CANDIDATES[name]:
        model = cr_create_model(name, settings).fit(train_features, train_target)
        probability = model.predict_proba(validation_features)[:, 1]
        score = float(roc_auc_score(validation_target, probability))
        if best is None or score > best["validation_roc_auc"]:
            best = {
                "name": name,
                "model": model,
                "settings": settings,
                "validation_roc_auc": score,
                "validation_raw": probability,
            }
    assert best is not None
    raw = best.pop("validation_raw")
    best["calibrator"] = CrPlattCalibrator().fit(raw, validation_target)
    best["validation_probability"] = best["calibrator"].transform(raw)
    return best


def cr_predict_default_probability(
    fitted: dict[str, Any], features: pd.DataFrame
) -> np.ndarray:
    """Return calibrated default probabilities."""

    raw = fitted["model"].predict_proba(features)[:, 1]
    return fitted["calibrator"].transform(raw)
