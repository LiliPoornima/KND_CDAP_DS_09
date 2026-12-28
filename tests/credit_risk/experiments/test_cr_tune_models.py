"""Tests for model tuning and early stopping."""

import numpy as np
import pandas as pd
import pytest

from backend.src.credit_risk.common import cr_models
from backend.src.credit_risk.experiments.cr_tune_models import SEARCH_SPACES, cr_candidates


def test_candidates_are_different_and_the_same_every_run():
    first = cr_candidates(SEARCH_SPACES["LightGBM"], 16)
    assert first == cr_candidates(SEARCH_SPACES["LightGBM"], 16)
    assert len({str(c) for c in first}) == 16
    assert len(cr_candidates(SEARCH_SPACES["Logistic Regression"], 50)) == 6


@pytest.mark.parametrize("name", cr_models.BOOSTED)
def test_early_stopping_keeps_fewer_trees_and_records_them(name):
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(600, 4)), columns=list("abcd"))
    y = (x["a"] + rng.normal(scale=2, size=600) > 0).astype(int).to_numpy()
    model, used = cr_models.cr_fit_classifier(
        name, {"learning_rate": 0.3}, x[:400], y[:400], x[400:], y[400:]
    )
    assert 1 <= used["n_estimators"] < cr_models.MAX_TREES
    assert used["learning_rate"] == 0.3
    assert model.predict_proba(x[400:]).shape == (200, 2)


def test_settings_override_the_defaults():
    model = cr_models.cr_create_classifier("LightGBM", {"n_estimators": 7, "num_leaves": 5})
    assert (model.n_estimators, model.num_leaves) == (7, 5)
    with pytest.raises(ValueError):
        cr_models.cr_create_classifier("Unknown", {})


def test_a_stopped_run_continues_where_it_stopped(tmp_path):
    from backend.src.credit_risk.experiments.cr_tune_models import cr_tune

    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    y = (x["a"] + rng.normal(size=300) > 0).astype(int).to_numpy()
    data = {"x": {"train": x[:200], "validation": x[200:]}, "y": {"train": y[:200], "validation": y[200:]}}

    first, _ = cr_tune(data, ["Logistic Regression"], tmp_path)
    saved = pd.read_csv(tmp_path / "tuning_results.csv")
    assert len(saved) == len(first) == 6
    # Pretend the run stopped after two settings.
    saved.head(2).assign(seconds=-1.0).to_csv(tmp_path / "tuning_results.csv", index=False)
    again, best = cr_tune(data, ["Logistic Regression"], tmp_path)
    assert len(again) == 6
    assert (again["seconds"] == -1.0).sum() == 2  # the two saved ones were not refitted
    assert best["Logistic Regression"]["validation_roc_auc"] == again["validation_roc_auc"].max()
