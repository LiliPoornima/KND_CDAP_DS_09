"""Tests for the main Component 1 experiment."""

import numpy as np
import pandas as pd
import pytest

from backend.src.credit_risk.experiments import cr_behaviour_ablation as study


BEHAVIOUR = [
    "BUREAU_PRIOR_CREDIT_COUNT",
    "BUREAU_DEBT",
    "PREVIOUS_COUNT",
    "INSTALLMENT_LATE_RATE",
    "POS_CASH_DPD",
    "CREDIT_CARD_DPD",
]
FEATURES = ["AMT_CREDIT", "NAME_CONTRACT_TYPE", "EXT_SOURCE_1", *BEHAVIOUR]


def _write(folder, rows=900):
    rng = np.random.default_rng(0)
    for split in ("train", "validation", "test"):
        data = pd.DataFrame(rng.normal(size=(rows, len(FEATURES))), columns=FEATURES)
        data["NAME_CONTRACT_TYPE"] = rng.choice(["Cash loans", "Revolving loans"], rows)
        data["BUREAU_PRIOR_CREDIT_COUNT"] = rng.choice([0, 1, 2, 3], rows)
        risk = data["INSTALLMENT_LATE_RATE"] + 0.5 * data["EXT_SOURCE_1"]
        data["TARGET"] = (risk + rng.normal(size=rows) > 1.2).astype(int)
        data.to_csv(folder / f"{split}_processed.csv", index=False)
    pd.DataFrame(
        {"CODE_GENDER": rng.choice(["F", "M", "XNA"], rows, p=[0.6, 0.39, 0.01]),
         "AGE_YEARS": rng.uniform(20, 70, rows)}
    ).to_csv(folder / "test_groups.csv", index=False)


def test_feature_sets_add_and_remove_one_type():
    sets = study.cr_feature_sets(FEATURES)
    assert sets["application only"] == ["AMT_CREDIT", "NAME_CONTRACT_TYPE"]
    assert sets["conventional"] == FEATURES[:3]
    assert sets["conventional + instalment payments"] == [*FEATURES[:3], "INSTALLMENT_LATE_RATE"]
    assert "BUREAU_DEBT" not in sets["without credit bureau records"]
    assert study.cr_reference("conventional + credit card use") == "conventional"
    assert study.cr_reference("without credit card use") == "full"
    assert study.cr_reference("full") is None
    assert study.cr_data_type("without credit card use") == "credit card use"


def test_measures_report_each_borrower_type_and_group():
    y = np.array([0, 0, 1, 1] * 160)
    p = np.linspace(0.05, 0.9, 640)
    flag = (np.arange(640) >= 320).astype(float)
    groups = {
        "thin": np.arange(640) < 320,
        "age": np.repeat(np.arange(4), 160),
        "gender": np.tile([0, 1], 320),
    }
    out = study.cr_measures(y, p, flag, groups)
    assert out["thin_file_fpr_gap"] == pytest.approx(out["fpr_thin_file"] - out["fpr_with_record"])
    assert out["fpr_thin_file"] == 0.0 and out["fpr_with_record"] == 1.0
    assert out["age_fpr_gap"] == 1.0
    assert out["age_fpr_gap_thin_file"] == 0.0
    assert out["gender_fpr_gap"] == 0.0


def test_run_saves_every_table(tmp_path):
    _write(tmp_path)
    data = study.cr_load(tmp_path)
    assert data["groups"]["thin"].mean() == pytest.approx(0.25, abs=0.05)
    results = study.cr_run(data, n_bootstrap=20, stability_repeats=2)

    metrics = results["metrics"]
    assert len(metrics) == 13 + 3 * 3
    assert set(metrics["model"]) == set(study.MODEL_NAMES)
    changes = results["paired_differences"]
    added = changes[(changes["scenario"] == "conventional + instalment payments")
                    & (changes["measure"] == "roc_auc")].iloc[0]
    assert added["reference"] == "conventional" and added["lower"] > 0
    assert set(results["explanation_stability"]["borrower_type"]) == {"thin-file", "with bureau record"}
    assert {"borrower type", "age", "gender"} <= set(results["fairness_by_group"]["attribute"])
    assert set(results["calibration_by_group"]["borrower_type"]) == {"thin-file", "with bureau record"}
