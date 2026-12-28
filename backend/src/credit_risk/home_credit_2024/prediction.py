"""The two Home page assessment models, on the Home Credit 2024 data.

Both are LightGBM models on the processed split by time (train weeks 32-52,
validation 53-60, test 61-91), calibrated on validation rows:

* application only: the main application fields an officer can type in;
* with past records: the same fields plus a few inputs and a has-record flag
  for each of the five data types.

LightGBM reads the text fields as categories, so each SHAP value belongs to
one form field.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.src.credit_risk.common.cr_evaluation import cr_evaluate_binary_probabilities
from backend.src.credit_risk.common.cr_models import (
    MODEL_CANDIDATES,
    CrPlattCalibrator,
    cr_fit_classifier,
)
from backend.src.credit_risk.home_credit.prediction import (
    SERIOUS_BURDEN,
    STABLE_REFITS,
    SUGGESTIONS,
    UNSTABLE_AT_MOST,
    cr_loan_suggestion,
    cr_risk_level,
    cr_stability_label,
    cr_summarize_risk_levels,
)
from backend.src.credit_risk.home_credit_2024.data_loader import (
    APPLICATION_ONLY,
    PROCESSED_DIR,
    TARGET,
)

__all__ = [
    "SERIOUS_BURDEN", "STABLE_REFITS", "SUGGESTIONS", "UNSTABLE_AT_MOST",
    "cr_loan_suggestion", "cr_risk_level", "cr_stability_label",
]

INCOME = "APP_maininc_215A"
OCCUPATION_INCOME = "APP_mainoccupationinc_384A"
LOAN = "APP_credamount_770A"
INSTALMENT = "APP_annuity_780A"
PRICE = "APP_price_1097A"
DOWN_PAYMENT = "APP_downpmt_116A"
TERM = "APP_numinstls_657L"
RATE = "APP_eir_270L"
OFFER = "APP_isbidproduct_1095L"
LOAN_TYPE = "APP_credtype_322L"
INCOME_TYPE = "APP_incometype_1044T"
FAMILY = "APP_familystate_447L"
EMPLOYED_FROM = "APP_empl_employedfrom_271D"
EDUCATION = "APP_education_927M"
AMOUNT_COLUMNS = [INCOME, LOAN, INSTALMENT, PRICE]

# Loan type in the form, its code, and the disbursement and first-transaction
# codes that go with it in the training data.
LOAN_TYPES = {
    "Consumer loan (for a purchase in a store)": ("COL", "SBA", "POS"),
    "Cash loan": ("CAL", "GBA", "CASH"),
    "Revolving loan": ("REL", "SBA", "POS"),
}
INCOME_TYPES = {
    "Private sector employee": "PRIVATE_SECTOR_EMPLOYEE",
    "Government employee": "SALARIED_GOVT",
    "Employed (other)": "EMPLOYED",
    "Self-employed": "SELFEMPLOYED",
    "Retired / pensioner": "RETIRED_PENSIONER",
    "Disability income": "HANDICAPPED_2",
    "Other": "OTHER",
}
NOT_EMPLOYED = {"RETIRED_PENSIONER", "HANDICAPPED_2", "OTHER"}
FAMILY_STATES = {
    "Not reported": None,
    "Married": "MARRIED",
    "Living with a partner": "LIVING_WITH_PARTNER",
    "Single": "SINGLE",
    "Divorced": "DIVORCED",
    "Widowed": "WIDOWED",
}

# The short past-records part of the form: a few inputs an officer can read
# from each record, and its has-record flag.
BEHAVIOUR_INPUTS = {
    "credit bureau records": {
        "flag": "BUREAU_HAS_RECORD",
        "inputs": ["BUREAU_ACTIVE_COUNT", "BUREAU_LATE_SHARE", "BUREAU_ACTIVE_DEBT"],
    },
    "previous applications": {
        "flag": "PREVIOUS_HAS_RECORD",
        "inputs": ["PREVIOUS_APPLICATION_COUNT", "PREVIOUS_REJECTED_SHARE"],
    },
    "instalment payments": {
        "flag": "PAYMENT_HAS_RECORD",
        "inputs": [
            "PAYMENT_numinstpaid_4499208L",
            "PAYMENT_pctinstlsallpaidlate1d_3546856L",
            "PAYMENT_maxdpdlast24m_143P",
        ],
    },
    "tax registry": {
        "flag": "TAX_HAS_RECORD",
        "inputs": ["TAX_MEAN_AMOUNT", "TAX_RECORD_COUNT", "TAX_EMPLOYER_COUNT"],
    },
    "bank accounts": {
        "flag": "ACCOUNT_HAS_RECORD",
        "inputs": ["ACCOUNT_DEPOSIT_TOTAL_AMOUNT", "ACCOUNT_CARD_COUNT"],
    },
}
BEHAVIOUR_FEATURES = [
    column for spec in BEHAVIOUR_INPUTS.values() for column in (spec["flag"], *spec["inputs"])
]
FORM_FEATURES = APPLICATION_ONLY + BEHAVIOUR_FEATURES
FEATURE_DATA_TYPES = {
    **dict.fromkeys(APPLICATION_ONLY, "application details"),
    **{
        column: name
        for name, spec in BEHAVIOUR_INPUTS.items()
        for column in (spec["flag"], *spec["inputs"])
    },
}
# Fixed research levels on calibrated estimates; the training rate is about 3.4%.
HIGHER_RISK_CUTOFF = 0.05
FORM_MODEL = "LightGBM"


def cr24_thin_file(frame: pd.DataFrame) -> np.ndarray:
    """Thin-file means no credit bureau record."""
    return frame["BUREAU_HAS_RECORD"].fillna(0).to_numpy() == 0


def _as_categories(frame: pd.DataFrame, categories: dict[str, list]) -> pd.DataFrame:
    out = frame.copy()
    for column, levels in categories.items():
        if column in out:
            out[column] = pd.Categorical(out[column], categories=levels)
    return out


def cr24_prepare_application(raw: dict[str, Any] | pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    """Turn one set of form answers into the model's row.

    ``raw`` holds the application columns by name, a ``loan_type`` label from
    ``LOAN_TYPES``, and for each data type its flag and inputs. A type whose
    flag is 0 or missing gets the values that applicants with no such record
    have in the training data.
    """
    if isinstance(raw, pd.DataFrame):
        if len(raw) != 1:
            raise ValueError("Provide exactly one application row.")
        raw = raw.iloc[0].to_dict()
    row: dict[str, Any] = {column: raw.get(column, np.nan) for column in APPLICATION_ONLY}
    code, disbursement, transaction = LOAN_TYPES[raw["loan_type"]]
    row[LOAN_TYPE] = code
    row["APP_disbursementtype_67L"] = disbursement
    row["APP_inittransactioncode_186L"] = transaction
    row[OCCUPATION_INCOME] = raw.get(OCCUPATION_INCOME, raw.get(INCOME, np.nan))
    for spec in BEHAVIOUR_INPUTS.values():
        has = raw.get(spec["flag"])
        has = int(0 if has is None or pd.isna(has) else has > 0)
        row[spec["flag"]] = has
        for column in spec["inputs"]:
            value = raw.get(column, np.nan) if has else bundle["no_record_values"][column]
            row[column] = np.nan if value is None else value
    frame = pd.DataFrame([row])
    for column in bundle["features"]:
        if column not in bundle["categories"]:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    return _as_categories(frame, bundle["categories"]).loc[:, bundle["features"]]


def cr24_predict(bundle: dict[str, Any], applicant: pd.DataFrame) -> float:
    """Return one validation-calibrated payment-difficulty probability."""
    if list(applicant.columns) != bundle["features"]:
        raise ValueError("Applicant columns do not match the model schema.")
    raw = bundle["model"].predict_proba(applicant)[:, 1]
    return float(bundle["calibrator"].transform(raw)[0])


def cr24_contributions(model, applicant: pd.DataFrame) -> pd.Series:
    """LightGBM's exact SHAP values (log-odds) for one applicant, per feature."""
    values = model.predict(applicant, pred_contrib=True)[0]
    return pd.Series(values[:-1], index=applicant.columns)


def cr24_reason_stability(bundle: dict[str, Any], applicant: pd.DataFrame, top: int = 10) -> dict[str, int]:
    """Count the refitted models that put each feature in this applicant's top ``top``."""
    counts = dict.fromkeys(bundle["features"], 0)
    for model in bundle["refits"]:
        for feature in cr24_contributions(model, applicant).abs().nlargest(top).index:
            counts[feature] += 1
    return counts


def cr24_fit_form_model(
    processed_dir: str | Path = PROCESSED_DIR,
    *,
    include_behaviour: bool,
    refits: int = STABLE_REFITS,
) -> dict[str, Any]:
    """Fit one form model, calibrate it on validation rows, and test it.

    ``refits`` extra models, each on a 70% sample of the training rows with
    the same number of trees, give every reason a stability count.
    """
    features = FORM_FEATURES if include_behaviour else APPLICATION_ONLY
    source = Path(processed_dir)
    columns = list(dict.fromkeys([*FORM_FEATURES, TARGET]))
    splits = {name: pd.read_parquet(source / f"{name}.parquet", columns=columns)
              for name in ("train", "validation", "test")}
    text = [c for c in FORM_FEATURES if not pd.api.types.is_numeric_dtype(splits["train"][c])]
    categories = {c: sorted(splits["train"][c].dropna().astype(str).unique()) for c in text}
    for name, frame in splits.items():
        for column in text:
            frame[column] = frame[column].astype("string").astype(object)
        splits[name] = _as_categories(frame, categories)
    train, validation, test = splits["train"], splits["validation"], splits["test"]

    settings = MODEL_CANDIDATES[FORM_MODEL][0]
    model, used = cr_fit_classifier(
        FORM_MODEL, settings, train[features], train[TARGET],
        validation[features], validation[TARGET],
    )
    calibrator = CrPlattCalibrator().fit(model.predict_proba(validation[features])[:, 1], validation[TARGET])
    refitted = []
    for seed in range(refits):
        sample, _ = train_test_split(train, train_size=0.7, stratify=train[TARGET], random_state=seed)
        refitted.append(cr_fit_classifier(FORM_MODEL, {**used, "random_state": seed},
                                          sample[features], sample[TARGET])[0])

    probability = calibrator.transform(model.predict_proba(test[features])[:, 1])
    thin = cr24_thin_file(test)
    everyone = np.ones(len(test), bool)
    metrics = {
        label: cr_evaluate_binary_probabilities(
            test.loc[rows, TARGET], probability[rows], threshold=HIGHER_RISK_CUTOFF,
            target_names=("No recorded difficulty", "Recorded difficulty"),
        )
        for label, rows in (("All test applicants", everyone), ("Thin-file", thin),
                            ("With bureau record", ~thin))
    }
    levels = pd.concat(
        [cr_summarize_risk_levels(test.loc[rows, TARGET], probability[rows], HIGHER_RISK_CUTOFF)
         .assign(borrower_type=label)
         for label, rows in (("All", everyone), ("Thin-file", thin))],
        ignore_index=True,
    )
    income = train[INCOME].where(train[INCOME] > 0)
    ratios = {
        "instalment_to_income": (train[INSTALMENT] / income).quantile([0.5, 0.9]).tolist(),
        "loan_to_income": (train[LOAN] / income).quantile([0.5, 0.9]).tolist(),
    }
    no_record = {}
    for spec in BEHAVIOUR_INPUTS.values():
        rows = train[spec["flag"]].fillna(0) == 0
        for column in spec["inputs"]:
            values = train.loc[rows, column]
            no_record[column] = float(values.median()) if values.notna().mean() > 0.5 else np.nan
    return {
        "name": "With past records" if include_behaviour else "Application only",
        "features": features,
        "categories": {c: v for c, v in categories.items() if c in features},
        "model": model,
        "settings": used,
        "calibrator": calibrator,
        "refits": refitted,
        "threshold": HIGHER_RISK_CUTOFF,
        "average_risk": float(train[TARGET].mean()),
        "no_record_values": no_record,
        "ratios": ratios,
        "test_metrics": metrics["All test applicants"],
        "metrics_by_type": metrics,
        "risk_levels": levels[levels["borrower_type"] == "All"].drop(columns="borrower_type"),
        "risk_levels_by_type": levels,
        "test_probability": probability,
        "test_target": test[TARGET].to_numpy(),
        "test_thin_file": thin,
        "training_amount_ranges": {
            column: {
                "lower_supported": float(train[column].quantile(0.01)),
                "upper_supported": float(train[column].quantile(0.99)),
            }
            for column in AMOUNT_COLUMNS
        },
        "test_rows": len(test),
        "training_rows": len(train),
    }


def cr24_reason_points(bundle: dict[str, Any], applicant: pd.DataFrame) -> tuple[pd.Series, float]:
    """Each feature's share of the change from a typical applicant, in percentage points.

    LightGBM gives exact SHAP values on the log-odds scale. The change from the
    typical (average log-odds) estimate to this applicant's calibrated estimate is
    shared out in proportion to them, so the points add up to that change and
    keep their signs. Returns the points and the typical estimate.
    """
    model = bundle["model"]
    values = model.predict(applicant, pred_contrib=True)[0]
    contributions, base = pd.Series(values[:-1], index=applicant.columns), float(values[-1])
    calibrator = bundle["calibrator"].model_
    slope = float(calibrator.coef_[0, 0])

    def calibrated(log_odds: float) -> float:
        return float(1 / (1 + np.exp(-(slope * log_odds + float(calibrator.intercept_[0])))))

    typical = calibrated(base)
    total = float(contributions.sum())
    probability = calibrated(base + total)
    scale = (
        (probability - typical) / total
        if abs(total) > 1e-9
        else slope * probability * (1 - probability)
    )
    return contributions * scale * 100, typical


def cr24_counterfactuals(bundle: dict[str, Any], raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Find the smallest single change to the loan that moves it out of Higher risk.

    Tries a smaller loan (with the instalment cut by the same share), a smaller
    instalment (a longer repayment period), and a higher verified income, in
    steps of 5%, up to half or double the current value.
    """
    threshold = bundle["threshold"]
    loan, instalment, income = (float(raw[c]) for c in (LOAN, INSTALMENT, INCOME))
    trials = {
        "Smaller loan amount": (LOAN, lambda f: {LOAN: loan * f, INSTALMENT: instalment * f},
                                np.arange(0.95, 0.49, -0.05)),
        "Smaller monthly instalment (longer repayment period)": (
            INSTALMENT, lambda f: {INSTALMENT: instalment * f}, np.arange(0.95, 0.49, -0.05)),
        "Higher verified income (for example a co-borrower)": (
            INCOME, lambda f: {INCOME: income * f, OCCUPATION_INCOME: income * f},
            np.arange(1.05, 2.01, 0.05)),
    }
    options = []
    for parameter, (column, change, factors) in trials.items():
        for factor in factors:
            # Round to 100: down when cutting, up when raising.
            step = np.floor if factor < 1 else np.ceil
            values = {k: float(step(v / 100) * 100) for k, v in change(float(factor)).items()}
            changed = {**raw, **values}
            new = cr24_predict(bundle, cr24_prepare_application(changed, bundle))
            if new < threshold:
                options.append({
                    "parameter": parameter,
                    "feature_name": column,
                    "current_value": float(raw[column]),
                    "suggested_value": changed[column],
                    "changes": values,
                    "new_probability": new,
                })
                break
    return options
