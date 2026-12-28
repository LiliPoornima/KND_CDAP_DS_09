"""Application-only Home Credit assessment for a research prototype."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from backend.src.credit_risk.common.cr_evaluation import (
    cr_analyze_probability_thresholds,
    cr_evaluate_binary_probabilities,
)
from backend.src.credit_risk.home_credit.feature_engineering import (
    cr_create_home_credit_features,
)
from backend.src.credit_risk.home_credit.preprocessing import TARGET_COLUMN
from backend.src.credit_risk.home_credit.training import (
    cr_train_home_credit_lightgbm,
    cr_train_home_credit_random_forest,
)
from backend.src.credit_risk.fairness.cr_fairness import (
    cr_analyze_group_fairness,
    cr_bootstrap_group_fairness,
    cr_bin_age_groups,
)


APPLICATION_FEATURES = [
    "NAME_CONTRACT_TYPE",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "CNT_CHILDREN",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "DAYS_EMPLOYED",
    "OCCUPATION_TYPE",
    "CNT_FAM_MEMBERS",
    "CREDIT_TO_INCOME_RATIO",
    "ANNUITY_TO_INCOME_RATIO",
    "CREDIT_TO_GOODS_RATIO",
    "ANNUITY_TO_CREDIT_RATIO",
    "YEARS_EMPLOYED",
]

# Used only to audit the held-out performance for applicants with no linked
# bureau, previous-application, installment, POS-cash, or card history.
LINKED_HISTORY_COLUMNS = [
    "BUREAU_PRIOR_CREDIT_COUNT",
    "PREVIOUS_APPLICATION_COUNT",
    "INSTALLMENT_DUE_COUNT",
    "POS_CASH_MONTH_COUNT",
    "CREDIT_CARD_MONTH_COUNT",
]

APPLICATION_AMOUNT_COLUMNS = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
]

# The short past-behaviour model: 11 inputs an officer can type, in five data
# types. "record" is the column that is zero when the applicant has no record
# of that type; the model also receives a has-record flag for each type.
BEHAVIOUR_INPUTS = {
    "credit bureau records": {
        "record": "BUREAU_PRIOR_CREDIT_COUNT",
        "flag": "HAS_BUREAU_RECORD",
        "inputs": [
            "BUREAU_ACTIVE_CREDIT_COUNT",
            "BUREAU_OVERDUE_CREDIT_RATE",
            "BUREAU_DEBT_TO_CREDIT_RATIO",
        ],
    },
    "previous applications": {
        "record": "PREVIOUS_APPLICATION_COUNT",
        "flag": "HAS_PREVIOUS_APPLICATION",
        "inputs": ["PREVIOUS_APPLICATION_COUNT", "PREVIOUS_REFUSAL_RATE"],
    },
    "instalment payments": {
        "record": "INSTALLMENT_DUE_COUNT",
        "flag": "HAS_INSTALMENT_RECORD",
        "inputs": ["INSTALLMENT_LATE_RATE", "INSTALLMENT_MEAN_LATE_DAYS"],
    },
    "point-of-sale and cash loans": {
        "record": "POS_CASH_MONTH_COUNT",
        "flag": "HAS_POS_CASH_RECORD",
        "inputs": ["POS_CASH_FUTURE_INSTALLMENTS_SUM", "POS_CASH_MEAN_DPD"],
    },
    "credit card use": {
        "record": "CREDIT_CARD_MONTH_COUNT",
        "flag": "HAS_CREDIT_CARD_RECORD",
        "inputs": ["CREDIT_CARD_UTILIZATION_RATIO", "CREDIT_CARD_MEAN_DPD"],
    },
}
BEHAVIOUR_FEATURES = [
    column
    for spec in BEHAVIOUR_INPUTS.values()
    for column in (spec["flag"], *spec["inputs"])
]
FORM_FEATURES = APPLICATION_FEATURES + BEHAVIOUR_FEATURES
# Which data type each model input belongs to, for reasons by data type.
FEATURE_DATA_TYPES = {
    **dict.fromkeys(APPLICATION_FEATURES, "application details"),
    **{
        column: name
        for name, spec in BEHAVIOUR_INPUTS.items()
        for column in (spec["flag"], *spec["inputs"])
    },
}
# Fixed research levels on calibrated estimates; the average rate is about 8%.
HIGHER_RISK_CUTOFF = 0.10
FORM_MODEL_SETTINGS = {"num_leaves": 31}
STABLE_REFITS = 5
UNSTABLE_AT_MOST = 2
SERIOUS_BURDEN = 0.30
SUGGESTIONS = ("Give the loan", "Check first", "Don't give this loan as requested")


def cr_add_record_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Add a has-record flag for each data type from its record column."""
    out = frame.copy()
    for spec in BEHAVIOUR_INPUTS.values():
        out[spec["flag"]] = (out[spec["record"]].fillna(0) > 0).astype(int)
    return out


def cr_thin_file(frame: pd.DataFrame) -> pd.Series:
    """Thin-file means no credit bureau record."""
    return frame["BUREAU_PRIOR_CREDIT_COUNT"].fillna(0).eq(0)


def cr_prepare_home_credit_application(
    raw_input: pd.DataFrame, features: list[str] = APPLICATION_FEATURES
) -> pd.DataFrame:
    """Create the model's features from questionnaire answers.

    Past-behaviour inputs are read from ``raw_input`` when ``features`` asks
    for them. A data type whose flag is 0 or missing is a type with no record:
    its inputs are set to 0, as in the training data.
    """
    if not isinstance(raw_input, pd.DataFrame) or len(raw_input) != 1:
        raise ValueError("Provide exactly one Home Credit application row.")
    if any(column in BEHAVIOUR_FEATURES for column in features):
        engineered = cr_prepare_home_credit_application(raw_input)
        for spec in BEHAVIOUR_INPUTS.values():
            has = int(raw_input.get(spec["flag"], pd.Series([0])).fillna(0).iloc[0] > 0)
            engineered[spec["flag"]] = has
            for column in spec["inputs"]:
                value = raw_input[column].iloc[0] if has and column in raw_input else 0.0
                engineered[column] = float(0.0 if pd.isna(value) else value)
        return engineered.loc[:, features]
    # The model uses only these application fields, so optional source fields
    # such as birth date and external bureau scores are not required at scoring.
    engineered = cr_create_home_credit_features(raw_input, strict=False)
    missing = [column for column in APPLICATION_FEATURES if column not in engineered]
    if missing:
        raise ValueError(f"Application input is missing model features: {missing}")
    return engineered.loc[:, APPLICATION_FEATURES]


def cr_predict_home_credit_application(bundle: dict[str, Any], applicant: pd.DataFrame) -> float:
    """Return one validation-calibrated payment-difficulty probability."""
    if not isinstance(applicant, pd.DataFrame) or len(applicant) != 1:
        raise ValueError("Provide exactly one prepared applicant row.")
    if list(applicant.columns) != bundle.get("features", APPLICATION_FEATURES):
        raise ValueError("Applicant columns do not match the model schema.")
    raw_probability = float(bundle["model"].predict_proba(applicant)[0, 1])
    clipped = float(np.clip(raw_probability, 1e-6, 1 - 1e-6))
    log_odds = np.array([[np.log(clipped / (1 - clipped))]])
    return float(bundle["calibrator"].predict_proba(log_odds)[0, 1])


def cr_risk_level(probability: float, threshold: float) -> str:
    """Return Lower, Average, or Higher for one calibrated estimate.

    Higher starts at the validation-selected threshold. Average starts at 70%
    of it, which is close to the overall difficulty rate.
    """
    if probability >= threshold:
        return "Higher"
    return "Average" if probability >= 0.70 * threshold else "Lower"


def cr_summarize_risk_levels(
    target: pd.Series, probability: np.ndarray, threshold: float
) -> pd.DataFrame:
    """Count applicants and recorded difficulty in each risk level."""
    levels = [cr_risk_level(value, threshold) for value in probability]
    table = (
        pd.DataFrame({"level": levels, "target": np.asarray(target)})
        .groupby("level")["target"]
        .agg(applicants="size", recorded_difficulty="sum")
        .reindex(["Lower", "Average", "Higher"], fill_value=0)
        .reset_index()
    )
    table["difficulty_rate"] = table["recorded_difficulty"] / table["applicants"]
    return table


def cr_fit_home_credit_application_model(
    prepared_dir: str | Path,
) -> dict[str, Any]:
    """Fit and evaluate the application-only baseline using saved splits.

    The validation-selected threshold and held-out metrics are both specific to
    this 20-feature model. No linked-history feature is given to the estimator.
    """
    source = Path(prepared_dir)
    usecols = list(dict.fromkeys([
        *APPLICATION_FEATURES,
        *LINKED_HISTORY_COLUMNS,
        TARGET_COLUMN,
    ]))
    train = pd.read_csv(source / "train_processed.csv", usecols=usecols)
    validation = pd.read_csv(source / "validation_processed.csv", usecols=usecols)
    test = pd.read_csv(source / "test_processed.csv", usecols=usecols)
    test_groups = pd.read_csv(source / "test_groups.csv")
    if len(test_groups) != len(test):
        raise ValueError("Home Credit test groups do not align with the test split.")

    model = cr_train_home_credit_random_forest(
        train[APPLICATION_FEATURES + [TARGET_COLUMN]],
        target_column=TARGET_COLUMN,
    )
    training_amount_ranges = {
        column: {
            "lower_supported": float(train[column].quantile(0.01)),
            "upper_supported": float(train[column].quantile(0.99)),
        }
        for column in APPLICATION_AMOUNT_COLUMNS
    }
    calibration_features, threshold_features, calibration_target, threshold_target = (
        train_test_split(
            validation[APPLICATION_FEATURES],
            validation[TARGET_COLUMN],
            test_size=0.5,
            random_state=42,
            stratify=validation[TARGET_COLUMN],
        )
    )

    def _log_odds(probability: np.ndarray) -> np.ndarray:
        clipped = np.clip(probability, 1e-6, 1 - 1e-6)
        return np.log(clipped / (1 - clipped)).reshape(-1, 1)

    calibration_raw_probability = model.predict_proba(calibration_features)[:, 1]
    calibrator = LogisticRegression(random_state=42)
    calibrator.fit(_log_odds(calibration_raw_probability), calibration_target)

    def calibrated_probability(features: pd.DataFrame) -> np.ndarray:
        raw_probability = model.predict_proba(features)[:, 1]
        return calibrator.predict_proba(_log_odds(raw_probability))[:, 1]

    validation_probability = calibrated_probability(threshold_features)
    threshold_table = cr_analyze_probability_thresholds(
        threshold_target, validation_probability
    )
    selected = threshold_table.sort_values(
        ["F1-score", "Precision", "Threshold"],
        ascending=[False, False, False],
        kind="stable",
    ).iloc[0]
    threshold = float(selected["Threshold"])
    test_probability = calibrated_probability(test[APPLICATION_FEATURES])
    test_metrics = cr_evaluate_binary_probabilities(
        test[TARGET_COLUMN], test_probability, threshold=threshold,
        target_names=("No recorded difficulty", "Recorded difficulty"),
    )
    test_prediction = (test_probability >= threshold).astype(int)
    fairness_results = {}
    fairness_uncertainty = {}
    for attribute, groups in (
        ("gender", test_groups["CODE_GENDER"]),
        ("age", cr_bin_age_groups(test_groups["AGE_YEARS"])),
    ):
        fairness_results[attribute] = cr_analyze_group_fairness(
            test[TARGET_COLUMN], test_prediction, groups,
            attribute_name=attribute,
        )
        fairness_uncertainty[attribute] = cr_bootstrap_group_fairness(
            test[TARGET_COLUMN], test_prediction, groups,
            attribute_name=attribute, n_bootstrap=1000, random_state=42,
        )

    no_history = test[LINKED_HISTORY_COLUMNS].fillna(0).eq(0).all(axis=1)
    no_history_frame = test.loc[no_history]
    no_history_metrics = None
    if no_history_frame[TARGET_COLUMN].nunique() == 2:
        no_history_metrics = cr_evaluate_binary_probabilities(
            no_history_frame[TARGET_COLUMN],
            test_probability[no_history.to_numpy()],
            threshold=threshold,
            target_names=("No recorded difficulty", "Recorded difficulty"),
        )

    return {
        "model": model,
        "calibrator": calibrator,
        "threshold": threshold,
        "validation_f1": float(selected["F1-score"]),
        "test_metrics": test_metrics,
        "fairness_results": fairness_results,
        "fairness_uncertainty": fairness_uncertainty,
        "training_amount_ranges": training_amount_ranges,
        "risk_levels": cr_summarize_risk_levels(
            test[TARGET_COLUMN], test_probability, threshold
        ),
        "test_rows": len(test),
        "no_history_rows": len(no_history_frame),
        "no_history_events": int(no_history_frame[TARGET_COLUMN].sum()),
        "no_history_metrics": no_history_metrics,
        "training_rows": len(train),
        "validation_rows": len(validation),
        "calibration_rows": len(calibration_features),
        "threshold_selection_rows": len(threshold_features),
    }


def cr_compute_home_credit_counterfactuals(
    bundle: dict[str, Any],
    raw_input: pd.DataFrame,
    target_probability: float | None = None,
) -> list[dict[str, Any]]:
    """Identify actionable parameter changes that reduce payment-difficulty probability below threshold.

    When an applicant is predicted as 'NO' (probability >= threshold), this function
    tries lower installments, smaller loans, and higher household income, and returns the
    smallest tested change that moves the estimate below the cutoff. Asset ownership is not
    offered as a change: the model knows whether an applicant owns property or a car, not
    whether it is pledged as collateral.
    """
    if not isinstance(raw_input, pd.DataFrame) or len(raw_input) != 1:
        raise ValueError("Provide exactly one Home Credit application row.")

    threshold = float(bundle["threshold"])
    target_cutoff = target_probability if target_probability is not None else threshold

    applicant = cr_prepare_home_credit_application(raw_input, bundle.get("features", APPLICATION_FEATURES))
    current_prob = cr_predict_home_credit_application(bundle, applicant)

    # If applicant is already below threshold, no recourse needed
    if current_prob < target_cutoff:
        return []

    counterfactuals: list[dict[str, Any]] = []
    current_credit = float(raw_input.loc[0, "AMT_CREDIT"])
    current_annuity = float(raw_input.loc[0, "AMT_ANNUITY"])
    current_income = float(raw_input.loc[0, "AMT_INCOME_TOTAL"])

    # 1. Option: Reduce the installment (longer repayment period)
    best_annuity = None
    for factor in np.linspace(0.95, 0.30, 27):
        test_annuity = round(current_annuity * factor, -2)
        if test_annuity <= 0:
            continue
        test_raw = raw_input.copy()
        test_raw["AMT_ANNUITY"] = test_annuity
        p = cr_predict_home_credit_application(
            bundle, cr_prepare_home_credit_application(test_raw, bundle.get("features", APPLICATION_FEATURES))
        )
        if p < target_cutoff:
            best_annuity = (test_annuity, p)
            break
    if best_annuity:
        test_annuity, p = best_annuity
        diff = current_annuity - test_annuity
        pct = (diff / current_annuity) * 100
        counterfactuals.append(
            {
                "parameter": "Installment (longer repayment period)",
                "feature_name": "AMT_ANNUITY",
                "current_value": current_annuity,
                "suggested_value": test_annuity,
                "change_amount": -diff,
                "change_percent": -pct,
                "new_probability": p,
                "new_decision": "YES",
                "action": (
                    f"Extend the repayment period so the installment drops from "
                    f"{current_annuity:,.0f} to {test_annuity:,.0f} (a reduction of "
                    f"{diff:,.0f} or {pct:.0f}%)."
                ),
            }
        )

    # 2. Option: Reduce requested loan amount (with proportional installment)
    best_credit = None
    for factor in np.linspace(0.95, 0.25, 29):
        test_credit = round(current_credit * factor, -3)
        if test_credit <= 0:
            continue
        test_annuity = round(current_annuity * (test_credit / current_credit), -2)
        test_raw = raw_input.copy()
        test_raw["AMT_CREDIT"] = test_credit
        test_raw["AMT_ANNUITY"] = test_annuity
        p = cr_predict_home_credit_application(
            bundle, cr_prepare_home_credit_application(test_raw, bundle.get("features", APPLICATION_FEATURES))
        )
        if p < target_cutoff:
            best_credit = (test_credit, test_annuity, p)
            break
    if best_credit:
        test_credit, test_annuity, p = best_credit
        diff = current_credit - test_credit
        pct = (diff / current_credit) * 100
        counterfactuals.append(
            {
                "parameter": "Requested loan amount",
                "feature_name": "AMT_CREDIT",
                "current_value": current_credit,
                "suggested_value": test_credit,
                "change_amount": -diff,
                "change_percent": -pct,
                "new_probability": p,
                "new_decision": "YES",
                "action": (
                    f"Reduce the loan request from {current_credit:,.0f} to "
                    f"{test_credit:,.0f} (down by {diff:,.0f} or {pct:.0f}%), with "
                    f"proportional installment ~{test_annuity:,.0f}."
                ),
            }
        )

    # 3. Option: Increase income / Add co-borrower
    best_income = None
    for factor in np.linspace(1.10, 2.50, 29):
        test_income = round(current_income * factor, -3)
        test_raw = raw_input.copy()
        test_raw["AMT_INCOME_TOTAL"] = test_income
        p = cr_predict_home_credit_application(
            bundle, cr_prepare_home_credit_application(test_raw, bundle.get("features", APPLICATION_FEATURES))
        )
        if p < target_cutoff:
            best_income = (test_income, p)
            break
    if best_income:
        test_income, p = best_income
        diff = test_income - current_income
        pct = (diff / current_income) * 100
        counterfactuals.append(
            {
                "parameter": "Income / co-applicant",
                "feature_name": "AMT_INCOME_TOTAL",
                "current_value": current_income,
                "suggested_value": test_income,
                "change_amount": diff,
                "change_percent": pct,
                "new_probability": p,
                "new_decision": "YES",
                "action": (
                    f"Add a co-borrower or verify additional household income of at least "
                    f"{diff:,.0f} (raising total verified income to {test_income:,.0f})."
                ),
            }
        )

    # 4. Option: Combined moderate loan adjustment & tenure extension
    if not best_credit or best_credit[0] < current_credit * 0.70:
        for credit_factor, ann_factor in [(0.85, 0.75), (0.80, 0.70), (0.75, 0.65)]:
            test_credit = round(current_credit * credit_factor, -3)
            test_annuity = round(current_annuity * ann_factor, -2)
            test_raw = raw_input.copy()
            test_raw["AMT_CREDIT"] = test_credit
            test_raw["AMT_ANNUITY"] = test_annuity
            p = cr_predict_home_credit_application(
                bundle, cr_prepare_home_credit_application(test_raw, bundle.get("features", APPLICATION_FEATURES))
            )
            if p < target_cutoff:
                counterfactuals.append(
                    {
                        "parameter": "Smaller loan and longer repayment period",
                        "feature_name": "AMT_CREDIT_AND_ANNUITY",
                        "current_value": f"{current_credit:,.0f} / {current_annuity:,.0f}",
                        "suggested_value": f"{test_credit:,.0f} / {test_annuity:,.0f}",
                        "change_amount": -(current_credit - test_credit),
                        "change_percent": -((1 - credit_factor) * 100),
                        "new_probability": p,
                        "new_decision": "YES",
                        "action": (
                            f"Restructure the request: reduce loan amount to {test_credit:,.0f} "
                            f"(-{(1-credit_factor)*100:.0f}%) and lower installment to "
                            f"{test_annuity:,.0f} (-{(1-ann_factor)*100:.0f}%)."
                        ),
                    }
                )
                break

    return counterfactuals


def _log_odds(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def cr_fit_home_credit_form_model(
    prepared_dir: str | Path,
    *,
    include_behaviour: bool,
    refits: int = STABLE_REFITS,
) -> dict[str, Any]:
    """Fit a Home page assessment model on the saved splits.

    Both versions are LightGBM with no class weights. The application-only
    version uses the 20 application fields; the past-behaviour version adds the
    11 behaviour inputs and five has-record flags. Probabilities are calibrated
    on validation rows, and ``refits`` extra models on 70% samples of the
    training rows give each reason a stability count.
    """
    features = FORM_FEATURES if include_behaviour else APPLICATION_FEATURES
    source = Path(prepared_dir)
    records = [spec["record"] for spec in BEHAVIOUR_INPUTS.values()]
    flags = {spec["flag"] for spec in BEHAVIOUR_INPUTS.values()}
    needed = [c for c in FORM_FEATURES if c not in flags]
    usecols = list(dict.fromkeys([*needed, *records, TARGET_COLUMN]))
    splits = {
        name: cr_add_record_flags(pd.read_csv(source / f"{name}_processed.csv", usecols=usecols))
        for name in ("train", "validation", "test")
    }
    train, validation, test = splits["train"], splits["validation"], splits["test"]

    def fit(frame: pd.DataFrame):
        return cr_train_home_credit_lightgbm(
            frame[features + [TARGET_COLUMN]], settings=FORM_MODEL_SETTINGS
        )

    model = fit(train)
    calibrator = LogisticRegression(C=1e6, max_iter=1000).fit(
        _log_odds(model.predict_proba(validation[features])[:, 1]),
        validation[TARGET_COLUMN],
    )

    def calibrated(frame: pd.DataFrame) -> np.ndarray:
        return calibrator.predict_proba(_log_odds(model.predict_proba(frame[features])[:, 1]))[:, 1]

    refitted = []
    for seed in range(refits):
        sample, _ = train_test_split(
            train, train_size=0.7, stratify=train[TARGET_COLUMN], random_state=seed
        )
        refitted.append(fit(sample))

    probability = calibrated(test)
    thin = cr_thin_file(test).to_numpy()
    metrics = {}
    for label, rows in (
        ("All test applicants", np.ones(len(test), bool)),
        ("Thin-file", thin),
        ("With bureau record", ~thin),
    ):
        metrics[label] = cr_evaluate_binary_probabilities(
            test.loc[rows, TARGET_COLUMN], probability[rows], threshold=HIGHER_RISK_CUTOFF,
            target_names=("No recorded difficulty", "Recorded difficulty"),
        )
    levels = []
    for label, rows in (("All", np.ones(len(test), bool)), ("Thin-file", thin)):
        levels.append(
            cr_summarize_risk_levels(
                test.loc[rows, TARGET_COLUMN], probability[rows], HIGHER_RISK_CUTOFF
            ).assign(borrower_type=label)
        )
    return {
        "name": "With past behaviour" if include_behaviour else "Application only",
        "features": features,
        "model": model,
        "calibrator": calibrator,
        "refits": refitted,
        "threshold": HIGHER_RISK_CUTOFF,
        "test_metrics": metrics["All test applicants"],
        "metrics_by_type": metrics,
        "risk_levels": levels[0].drop(columns="borrower_type"),
        "risk_levels_by_type": pd.concat(levels, ignore_index=True),
        "test_probability": probability,
        "test_target": test[TARGET_COLUMN].to_numpy(),
        "test_thin_file": thin,
        "training_amount_ranges": {
            column: {
                "lower_supported": float(train[column].quantile(0.01)),
                "upper_supported": float(train[column].quantile(0.99)),
            }
            for column in APPLICATION_AMOUNT_COLUMNS
        },
        "test_rows": len(test),
        "training_rows": len(train),
    }


def cr_source_features(model, features: list[str]) -> list[str]:
    """Map each encoded column of a fitted pipeline to its form feature."""
    by_length = sorted(features, key=len, reverse=True)
    sources = []
    for name in model[:-1].get_feature_names_out():
        name = name.split("__", 1)[-1].removeprefix("missingindicator_")
        sources.append(
            name if name in features
            else next(f for f in by_length if name.startswith(f"{f}_"))
        )
    return sources


def cr_reason_stability(
    bundle: dict[str, Any], applicant: pd.DataFrame, top: int = 10
) -> dict[str, int]:
    """Count the refitted models that put each feature in this applicant's top ``top``.

    Uses LightGBM's exact tree contributions, added up per form feature.
    """
    counts = dict.fromkeys(bundle["features"], 0)
    for model in bundle["refits"]:
        encoded = model[:-1].transform(applicant[bundle["features"]])
        encoded = encoded.toarray() if hasattr(encoded, "toarray") else encoded
        contributions = model[-1].predict(np.asarray(encoded, dtype=float), pred_contrib=True)[0, :-1]
        totals = (
            pd.Series(np.abs(contributions), index=cr_source_features(model, bundle["features"]))
            .groupby(level=0)
            .sum()
        )
        for feature in totals.nlargest(top).index:
            counts[feature] += 1
    return counts


def cr_stability_label(count: int, refits: int = STABLE_REFITS) -> str:
    """Describe how many refitted models agree on a reason."""
    if count >= refits:
        return f"Stable ({count} of {refits})"
    if count <= UNSTABLE_AT_MOST:
        return f"Check by hand ({count} of {refits})"
    return f"Mostly stable ({count} of {refits})"


def cr_loan_suggestion(level: str, serious: list[str], other: list[str]) -> str:
    """Return the loan suggestion for a risk level and its warnings.

    Higher risk with a serious warning: don't give this loan as requested.
    Higher risk otherwise, or any warning at a lower level: check first.
    Otherwise: give the loan. The officer always decides.
    """
    if level == "Higher":
        return SUGGESTIONS[2] if serious else SUGGESTIONS[1]
    return SUGGESTIONS[1] if serious or other else SUGGESTIONS[0]
