"""Improved Bondora models, with settings chosen on validation data only.

Class weighting is left out because it inflates predicted default risk. One
setting per model is shared by all countries: the best mean validation ROC-AUC
over the three countries and the local and transfer setups.
"""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from backend.src.credit_risk.home_credit.training import (
    _build_home_credit_pipeline,
)


def cr_train_bondora_logistic_regression(
    train_df: pd.DataFrame, target_column: str
) -> Pipeline:
    """Fit an unweighted Logistic Regression."""

    return _build_home_credit_pipeline(
        train_df,
        target_column=target_column,
        classifier=LogisticRegression(max_iter=1000, random_state=42),
        scale_numeric=True,
    )


def cr_train_bondora_random_forest(
    train_df: pd.DataFrame, target_column: str
) -> Pipeline:
    """Fit an unweighted Random Forest with at least 20 loans per leaf."""

    return _build_home_credit_pipeline(
        train_df,
        target_column=target_column,
        classifier=RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=42
        ),
        scale_numeric=False,
    )


def cr_train_bondora_gradient_boosting(
    train_df: pd.DataFrame, target_column: str
) -> Pipeline:
    """Fit gradient-boosted trees.

    Early stopping is off because its internal split ignores borrower IDs.
    """

    return _build_home_credit_pipeline(
        train_df,
        target_column=target_column,
        classifier=HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_leaf_nodes=31,
            max_iter=300,
            min_samples_leaf=100,
            early_stopping=False,
            random_state=42,
        ),
        scale_numeric=False,
    )


IMPROVED_MODELS = {
    "Logistic Regression": cr_train_bondora_logistic_regression,
    "Random Forest": cr_train_bondora_random_forest,
    "Gradient Boosting": cr_train_bondora_gradient_boosting,
}
