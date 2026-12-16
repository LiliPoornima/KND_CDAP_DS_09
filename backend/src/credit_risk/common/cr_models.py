"""The four credit-risk models, with shared preprocessing and calibration.

Every model receives the same inputs and the same number of candidate
settings. No class weights are used, because they distort probabilities.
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
MODEL_CANDIDATES: dict[str, list[dict[str, Any]]] = {
    "Logistic Regression": [{"C": 0.01}, {"C": 0.1}, {"C": 1.0}],
    "Random Forest": [
        {"min_samples_leaf": 25},
        {"min_samples_leaf": 100},
        {"min_samples_leaf": 250},
    ],
    "XGBoost": [{"max_depth": 3}, {"max_depth": 5}, {"max_depth": 7}],
    "LightGBM": [{"num_leaves": 7}, {"num_leaves": 31}, {"num_leaves": 95}],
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


def cr_create_model(name: str, settings: dict[str, Any]) -> Pipeline:
    """Return one unfitted model pipeline."""

    if name == "Logistic Regression":
        classifier: Any = LogisticRegression(max_iter=1000, **settings)
    elif name == "Random Forest":
        classifier = RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            max_samples=0.5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            **settings,
        )
    elif name == "XGBoost":
        classifier = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=20,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            **settings,
        )
    elif name == "LightGBM":
        classifier = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            min_child_samples=100,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
            **settings,
        )
    else:
        raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}.")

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
