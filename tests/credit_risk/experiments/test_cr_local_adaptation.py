"""Tests for the local adaptation experiment."""

import numpy as np
import pandas as pd

from backend.src.credit_risk.common.cr_neutral_features import (
    NEUTRAL_FEATURE_COLUMNS,
)
from backend.src.credit_risk.experiments import cr_local_adaptation as adaptation


def make_prepared(rows: int = 9_000) -> dict:
    """Return loans whose risk driver is reversed in Spain."""

    generator = np.random.default_rng(0)
    index = np.arange(rows) * 7 + 3
    country = np.array(adaptation.STUDY_COUNTRIES)[np.arange(rows) % 3]
    features = pd.DataFrame(
        generator.random((rows, len(NEUTRAL_FEATURE_COLUMNS))),
        columns=NEUTRAL_FEATURE_COLUMNS,
        index=index,
    )
    driver = features["loan_to_income"].to_numpy()
    chance = 0.1 + 0.6 * np.where(country == "ESP", 1 - driver, driver)
    return {
        "features": features,
        "target": pd.Series((generator.random(rows) < chance).astype(int), index=index),
        "groups": pd.DataFrame(
            {"credit_history": generator.choice(["Thin-file", "Has history"], rows)},
            index=index,
        ),
        "context": pd.DataFrame(
            {"country": country, "borrower_id": [f"P{i // 6}" for i in range(rows)]},
            index=index,
        ),
    }


def test_local_samples_are_nested_and_keep_borrowers_together():
    borrower = make_prepared()["context"]["borrower_id"]
    ordered = adaptation.cr_draw_local_loans(borrower, random_state=1)
    fit, calibrate = adaptation.cr_hold_out_borrowers(
        borrower[ordered[:600]], random_state=1
    )

    assert sorted(ordered) == sorted(borrower.index)
    in_order = borrower[ordered]
    assert (in_order != in_order.shift()).sum() == borrower.nunique()
    assert not set(borrower[fit]) & set(borrower[calibrate])
    assert len(fit) + len(calibrate) == 600


def test_only_local_training_fixes_a_reversed_risk_driver():
    results = adaptation.cr_run_local_adaptation(
        make_prepared(), local_sizes=[1_000], repeats=2
    )
    spain = results[results["country"] == "ESP"].groupby("strategy")["roc_auc"].mean()

    assert spain["transfer_only"] < 0.45
    assert spain["local_only"] > 0.6
    assert spain["combined"] > spain["transfer_only"]
    summary = adaptation.cr_summarise_adaptation(results)
    assert len(summary) == 3 * 6
    assert set(summary.loc[summary["strategy"] == "combined", "repeats"]) == {2}


def test_test_borrowers_are_never_used_for_fitting(monkeypatch):
    prepared = make_prepared()
    partition = adaptation.cr_split_by_borrower(prepared["context"]["borrower_id"])
    original = adaptation.cr_create_model

    def guarded(name, settings):
        model = original(name, settings)
        fit = model.fit

        def checked(features, target, **options):
            assert "test" not in set(partition.loc[features.index])
            return fit(features, target, **options)

        model.fit = checked
        return model

    monkeypatch.setattr(adaptation, "cr_create_model", guarded)
    adaptation.cr_run_local_adaptation(prepared, local_sizes=[500], repeats=1)


def test_calibration_never_reverses_the_ranking():
    probability = np.linspace(0.1, 0.9, 100)
    by_chance_reversed = pd.Series((np.arange(100) < 30).astype(int))
    new = np.array([0.2, 0.5, 0.8])
    adjusted, level_only = adaptation.cr_calibrate_without_reversal(
        probability, by_chance_reversed, new
    )
    same, _ = adaptation.cr_calibrate_without_reversal(
        probability, by_chance_reversed, probability
    )

    assert level_only
    assert (np.diff(adjusted) > 0).all()
    assert abs(same.mean() - 0.3) < 1e-6
    _, level_only = adaptation.cr_calibrate_without_reversal(
        probability, 1 - by_chance_reversed, new
    )
    assert not level_only
