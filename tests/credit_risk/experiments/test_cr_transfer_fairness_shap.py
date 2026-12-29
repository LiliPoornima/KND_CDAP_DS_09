"""Tests for the fairness and SHAP analysis of the transfer models."""

import numpy as np
import pandas as pd

from backend.src.credit_risk.common.cr_neutral_features import (
    NEUTRAL_FEATURE_COLUMNS,
)
from backend.src.credit_risk.experiments import cr_transfer_fairness_shap as analysis


def make_prepared(rows: int = 3_000) -> dict:
    """Return synthetic loans where only loan_to_income drives default."""

    generator = np.random.default_rng(0)
    index = np.arange(rows) * 7 + 3
    features = pd.DataFrame(
        generator.random((rows, len(NEUTRAL_FEATURE_COLUMNS))),
        columns=NEUTRAL_FEATURE_COLUMNS,
        index=index,
    )
    chance = 0.1 + 0.7 * features["loan_to_income"]
    return {
        "features": features,
        "target": pd.Series((generator.random(rows) < chance).astype(int), index=index),
        "groups": pd.DataFrame(
            {
                "credit_history": generator.choice(["Thin-file", "Has history"], rows),
                "age": generator.integers(20, 60, rows),
                "gender": generator.choice(["Female", "Male"], rows),
            },
            index=index,
        ),
        "context": pd.DataFrame(
            {
                "country": np.array(analysis.STUDY_COUNTRIES)[np.arange(rows) % 3],
                "borrower_id": [f"P{i // 2}" for i in range(rows)],
            },
            index=index,
        ),
    }


def test_balanced_threshold_does_not_flag_everyone_when_defaults_are_common():
    probability = np.linspace(0.3, 0.8, 1_000)
    target = pd.Series((np.random.default_rng(1).random(1_000) < probability).astype(int))
    threshold = analysis.cr_select_balanced_threshold(target, probability)

    assert 0.2 < (probability >= threshold).mean() < 0.8


def test_analysis_finds_the_true_driver_and_skips_spanish_gender():
    results = analysis.cr_run_transfer_fairness_shap(
        make_prepared(), model_names=["LightGBM"], shap_sample_size=200, n_bootstrap=100
    )
    top = results["shap_importance"].query("rank == 1")
    gaps = results["fairness_gaps"]

    assert len(top) == 6
    assert set(top["feature"]) == {"loan_to_income"}
    assert (top["direction"] > 0.5).all()
    assert len(results["shap_agreement"]) == 15
    assert "gender" not in set(gaps.query("country == 'ESP'")["attribute"])
    assert "gender" in set(gaps.query("country == 'EST'")["attribute"])
