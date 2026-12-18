"""Tests for the Home Credit feature-group study."""

import numpy as np
import pandas as pd
import pytest

from backend.src.credit_risk.experiments import cr_feature_group_study as study


FEATURES = [
    "AMT_CREDIT",
    "NAME_TYPE",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
    "EXT_SOURCE_1",
    "MEAN_EXTERNAL_SCORE",
    "BUREAU_DEBT",
    "BUREAU_BALANCE_COUNT",
    "PREVIOUS_COUNT",
    "INSTALLMENT_LATE_RATE",
    "POS_CASH_DPD",
    "CREDIT_CARD_DPD",
]


def _data(rows, seed):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.normal(size=(rows, len(FEATURES))), columns=FEATURES)
    data["TARGET"] = (data["BUREAU_DEBT"] + rng.normal(size=rows) > 0.5).astype(int)
    data.loc[::7, "EXT_SOURCE_1"] = np.nan
    data["NAME_TYPE"] = rng.choice(["a", "b_c"], rows)
    return data


def test_scenarios_remove_and_add_one_group_at_a_time():
    scenarios = {item["scenario"]: item for item in study.cr_feature_scenarios(FEATURES)}

    assert scenarios["full"]["columns"] == FEATURES
    assert scenarios["conventional_only"]["columns"] == FEATURES[:5]
    assert scenarios["behaviour_only"]["columns"] == FEATURES[5:]
    removed = set(FEATURES) - set(scenarios["without_bureau_history"]["columns"])
    assert removed == {"BUREAU_DEBT", "BUREAU_BALANCE_COUNT"}
    added = set(scenarios["conventional_plus_credit_card_use"]["columns"]) - set(FEATURES[:5])
    assert added == {"CREDIT_CARD_DPD"}
    assert scenarios["conventional_plus_credit_card_use"]["reference"] == "conventional_only"


def test_missing_group_is_reported():
    with pytest.raises(ValueError, match="credit_card_use"):
        study.cr_behaviour_groups(FEATURES[:-1])


def test_explanations_use_original_columns_and_explain_the_prediction():
    train, test = _data(600, 1), _data(20, 2)
    for trainer in (
        study.cr_train_home_credit_random_forest,
        study.cr_train_home_credit_lightgbm,
    ):
        model = trainer(train)
        background = train[FEATURES].head(50)
        values = study.cr_explain_by_source_column(model, test[FEATURES], background)
        assert list(values.columns) == FEATURES
        assert values.abs().mean().idxmax() == "BUREAU_DEBT"
        expected = (
            model.predict_proba(test[FEATURES])[:, 1]
            - model.predict_proba(background)[:, 1].mean()
        )
        np.testing.assert_allclose(values.sum(axis=1), expected, atol=1e-4)


def test_study_saves_every_table(tmp_path, monkeypatch):
    for seed, split in enumerate(("train", "validation", "test")):
        _data(500, seed).to_csv(tmp_path / f"{split}_processed.csv", index=False)
    rng = np.random.default_rng(0)
    pd.DataFrame(
        {"CODE_GENDER": rng.choice(["F", "M"], 500), "AGE_YEARS": rng.uniform(20, 69, 500)}
    ).to_csv(tmp_path / "test_groups.csv", index=False)
    monkeypatch.setattr(study, "RESAMPLE_STATES", [1, 2])
    monkeypatch.setattr(study, "EXPLAINED_ROWS", 20)

    results = study.cr_run_feature_group_study(tmp_path, tmp_path / "out", replicates=100)

    assert {path.stem for path in (tmp_path / "out").glob("*.csv")} == set(results)
    assert len(results["scenario_metrics"]) == 14 * 3
    assert len(results["explanation_agreement"]) == 3
    changes = results["feature_group_changes"]
    bureau = changes[
        (changes["scenario"] == "without_bureau_history") & (changes["metric"] == "roc_auc")
    ]
    assert (bureau["upper"] < 0).all()
