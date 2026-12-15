"""Tests for the shared models and the unseen-country experiment."""

import numpy as np
import pandas as pd
import pytest

from backend.src.credit_risk.common import cr_models
from backend.src.credit_risk.common.cr_models import (
    MODEL_CANDIDATES,
    MODEL_NAMES,
    cr_fit_calibrated_model,
    cr_predict_default_probability,
)
from backend.src.credit_risk.common.cr_neutral_features import (
    NEUTRAL_FEATURE_COLUMNS,
)
from backend.src.credit_risk.experiments import cr_country_transfer as transfer


def make_prepared(rows: int = 3_000) -> dict:
    """Return synthetic prepared data with one informative feature."""

    generator = np.random.default_rng(0)
    features = pd.DataFrame(
        generator.random((rows, len(NEUTRAL_FEATURE_COLUMNS))),
        columns=NEUTRAL_FEATURE_COLUMNS,
        index=np.arange(rows) * 7 + 3,
    )
    features.iloc[::9, 6] = np.nan
    chance = 0.1 + 0.6 * features["loan_to_income"]
    target = pd.Series(
        (generator.random(rows) < chance).astype(int), index=features.index
    )
    context = pd.DataFrame(
        {
            "country": np.array(transfer.STUDY_COUNTRIES)[np.arange(rows) % 3],
            "borrower_id": [f"P{i // 2}" for i in range(rows)],
        },
        index=features.index,
    )
    return {"features": features, "target": target, "context": context}


def test_every_model_gets_the_same_number_of_candidates():
    assert {len(MODEL_CANDIDATES[name]) for name in MODEL_NAMES} == {3}


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_learn_and_return_calibrated_probabilities(name):
    prepared = make_prepared()
    features, target = prepared["features"], prepared["target"]
    fitted = cr_fit_calibrated_model(
        name, features[:1800], target[:1800], features[1800:2400], target[1800:2400]
    )
    probability = cr_predict_default_probability(fitted, features[2400:])

    assert fitted["validation_roc_auc"] > 0.6
    assert ((probability > 0) & (probability < 1)).all()
    assert abs(probability.mean() - target[2400:].mean()) < 0.08


def test_split_never_shares_a_borrower():
    borrowers = make_prepared()["context"]["borrower_id"]
    partition = transfer.cr_split_by_borrower(borrowers)

    assert partition.groupby(borrowers).nunique().max() == 1
    assert partition.value_counts(normalize=True)["test"] == pytest.approx(0.2, abs=0.02)


def test_unseen_country_rows_never_reach_training_or_calibration(monkeypatch):
    prepared = make_prepared()
    country = prepared["context"]["country"]
    partition = transfer.cr_split_by_borrower(prepared["context"]["borrower_id"])
    seen: list[tuple[set, set]] = []
    original = cr_models.cr_fit_calibrated_model

    def record(name, train_x, train_y, valid_x, valid_y):
        assert set(partition.loc[train_x.index]) == {"train"}
        assert set(partition.loc[valid_x.index]) == {"validation"}
        used = set(country.loc[train_x.index]) | set(country.loc[valid_x.index])
        seen.append(used)
        return original(name, train_x, train_y, valid_x, valid_y)

    monkeypatch.setattr(transfer, "cr_fit_calibrated_model", record)
    results = transfer.cr_run_country_transfer(
        prepared, model_names=["Logistic Regression"], n_bootstrap=20
    )

    for position, code in enumerate(transfer.STUDY_COUNTRIES):
        assert seen[2 * position] == {code}
        assert code not in seen[2 * position + 1]
        assert len(seen[2 * position + 1]) == 2
    metrics = results["transfer_metrics"]
    assert len(metrics) == 6
    assert metrics.groupby("country")["test_loans"].nunique().eq(1).all()
