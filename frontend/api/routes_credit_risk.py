"""Component 1 (credit risk) endpoints for the React web app.

Everything here uses the Home Credit 2024 models and results, the same as the
Streamlit page. The assessment itself comes from
``frontend/components/credit_risk_assessment.py`` (``application_raw``,
``assess_application``, ``result_rows``), so both sites give the same result.
The research tables are read from ``outputs/credit_risk/home_credit_2024``.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from backend.src.credit_risk.home_credit_2024.prediction import (
    BEHAVIOUR_INPUTS,
    FAMILY_STATES,
    HIGHER_RISK_CUTOFF,
    INCOME,
    INCOME_TYPES,
    INSTALMENT,
    LOAN,
    LOAN_TYPES,
    NOT_EMPLOYED,
    OCCUPATION_INCOME,
    SUGGESTIONS,
    cr24_counterfactuals,
    cr24_predict,
    cr24_prepare_application,
    cr_risk_level,
)
from frontend.api.utils import (
    OUTPUTS_DIR,
    PROJECT_ROOT,
    clean_value,
    df_to_records,
    read_csv_safe,
    read_json_safe,
    read_text_safe,
)
from frontend.api.cr_assessment_helpers import (
    _build_pdf,
    _build_summary,
    _out_of_training_range,
    _validate_application,
)

APPLICATION_AMOUNT_COLUMNS = (
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
)

FEATURE_LABELS: dict[str, str] = {
    "AMT_INCOME_TOTAL": "Annual income",
    "AMT_CREDIT": "Requested loan amount",
    "AMT_ANNUITY": "Estimated annual installment",
    "AMT_GOODS_PRICE": "Goods / asset price",
    "CNT_CHILDREN": "Children",
    "CNT_FAM_MEMBERS": "Household size",
    "DAYS_EMPLOYED": "Years employed",
}


def _evaluate_loan_recommendation(probability: float, threshold: float) -> tuple[str, str]:
    if probability <= threshold:
        return (
            "YES",
            f"Estimated default probability ({probability:.1%}) is within the bank cutoff ({threshold:.1%}).",
        )
    return (
        "NO",
        f"Estimated default probability ({probability:.1%}) exceeds the bank cutoff ({threshold:.1%}).",
    )


def _classify_risk_category(probability: float, threshold: float) -> tuple[str, str]:
    if probability <= threshold * 0.7:
        return "Low Risk", "emerald"
    if probability <= threshold:
        return "Moderate Risk", "amber"
    return "High Risk", "rose"
from frontend.api.utils import OUTPUTS_DIR, PROJECT_ROOT, clean_value, read_csv_safe, read_text_safe
from frontend.components import credit_risk_assessment as cra

router = APIRouter(prefix="/api/credit-risk", tags=["credit-risk"])

RESULTS_ROOT = OUTPUTS_DIR / "credit_risk" / "home_credit_2024"
STUDY_DIR = RESULTS_ROOT / "behaviour_ablation"
FORM_DIR = RESULTS_ROOT / "form_models"
DICTIONARY = RESULTS_ROOT / "feature_dictionary.csv"
REPORT = PROJECT_ROOT / "docs" / "research" / "credit_risk_final_report.md"

DATASET = {
    "key": "home_credit_2024",
    "name": "Home Credit – Credit Risk Model Stability (2024)",
    "label": "Payment difficulty on a consumer loan",
    "split": "Split by time: training weeks 32–52, validation 53–60, test 61–91.",
    "thin_file": "Thin-file borrowers have no credit bureau record.",
    "limitations": (
        "One lender, no stated country. Tax-registry and bank-account records are the "
        "closest to alternative data, and few applicants have them."
    ),
}

# The officer's suggestion as the short code the rest of the web app uses.
RECOMMENDATION_CODES = dict(zip(SUGGESTIONS, ("YES", "REVIEW", "NO")))
# Model input -> form field, for the "Use in form" buttons.
FORM_FIELDS = {LOAN: "requested_credit", INSTALMENT: "instalment", INCOME: "income"}
DEFAULTS = {
    "income": 40000.0,
    "requested_credit": 36000.0,
    "instalment": 3000.0,
    "term": 12,
    "goods_price": 30000.0,
    "down_payment": 0.0,
    "years_employed": 4.0,
}
HINTS = {
    "requested_credit": "Half of the loans in the training data are between 20,000 and 63,000.",
    "instalment": "The typical instalment in the data is about 7.6% of monthly income.",
    "income": "Half of the incomes in the training data are between 30,000 and 60,000.",
    "interest_rate": "Enter 0 for an interest-free store loan.",
    "pre_offered": "In the data, about 1 in 10 loans was offered by the lender before the applicant asked.",
    "amounts": (
        "Amounts are monthly and must be on the same scale as the Home Credit data; they "
        "are not converted to any currency."
    ),
}
CREDIT_HISTORY = ["No known adverse history", "Adverse history", "Unknown / not reported"]

# Research tables ----------------------------------------------------------------

MAIN_MODEL = "LightGBM"
FEATURE_SETS = {
    "application only": "Main application fields only",
    "conventional": "All application details",
    "full": "Everything, with all past records",
}
DATA_TYPES = {
    "credit bureau records": "Credit bureau records",
    "previous applications": "Previous loan applications",
    "instalment payments": "Instalment payments to the lender",
    "tax registry": "Tax registry",
    "bank accounts": "Deposits and debit cards",
}
BORROWERS = {"thin_file": "Thin-file borrowers", "with_record": "Borrowers with a bureau record"}
BORROWER_TYPE_NAMES = {"thin_file": "thin-file", "with_record": "with bureau record"}
PREFIX_TYPES = {
    "BUREAU_": "Credit bureau records",
    "PREVIOUS_": "Previous loan applications",
    "PAYMENT_": "Instalment payments to the lender",
    "TAX_": "Tax registry",
    "ACCOUNT_": "Deposits and debit cards",
}
GENDERS = {"F": "Women", "M": "Men"}
FAIRNESS_VIEWS = {
    "borrower type": ("borrower type", "all", "Thin-file against others"),
    "age": ("age", "all", "Age, all applicants"),
    "gender": ("gender", "all", "Gender, all applicants"),
    "age thin": ("age", "thin-file", "Age, thin-file borrowers only"),
    "gender thin": ("gender", "thin-file", "Gender, thin-file borrowers only"),
}
GAP_MEASURES = {
    "thin_file_fpr_gap": "Thin-file against others",
    "age_fpr_gap": "Age, all applicants",
    "gender_fpr_gap": "Gender, all applicants",
    "age_fpr_gap_thin_file": "Age, thin-file only",
    "gender_fpr_gap_thin_file": "Gender, thin-file only",
}


# Models and cache -------------------------------------------------------------

_MODEL_LOCK = threading.Lock()
_MODELS: dict[tuple[int, ...], dict[str, dict[str, Any]]] = {}
_RESULT_LOCK = threading.Lock()
_RESULTS: OrderedDict[str, dict[str, Any]] = OrderedDict()
_KEEP_RESULTS = 32


def _models() -> dict[str, dict[str, Any]]:
    """The two form models, loaded once (fitted first if the data changed)."""
    signature = cra.form_data_signature()
    if signature is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "The processed Home Credit 2024 data is missing from "
                "data/credit_risk/home_credit_2024/processed. Build it with "
                "python -m backend.src.credit_risk.home_credit_2024.data_loader."
            ),
        )
    with _MODEL_LOCK:
        if signature not in _MODELS:
            _MODELS.clear()
            _MODELS[signature] = cra.read_form_models(signature)
        return _MODELS[signature]


# Payloads ---------------------------------------------------------------------


class RecordPayload(BaseModel):
    has_record: bool = False
    values: dict[str, float] = Field(default_factory=dict)


class DebtsPayload(BaseModel):
    provided: bool = False
    repayments: float = 0.0
    outstanding_balance: float = 0.0
    missed_payments: int = 0
    credit_history: str = CREDIT_HISTORY[0]


class ApplicantPayload(BaseModel):
    applicant_reference: str = "Applicant"
    loan_type: str
    requested_credit: float
    instalment: float
    term: int = 12
    goods_price: float | None = None
    down_payment: float = 0.0
    interest_rate: float | None = None  # Percent a year.
    pre_offered: bool = False
    income: float
    income_type: str
    family: str = "Not reported"
    employment_known: bool = True
    years_employed: float = 0.0
    records: dict[str, RecordPayload] = Field(default_factory=dict)
    debts: DebtsPayload = Field(default_factory=DebtsPayload)


class ReportPayload(ApplicantPayload):
    decision: str = cra.OFFICER_DECISIONS[0]
    notes: str = ""


class SimulationPayload(ApplicantPayload):
    sim_requested_credit: float
    sim_instalment: float
    sim_income: float


def _problem(message: str) -> HTTPException:
    return HTTPException(status_code=422, detail={"errors": [message]})


def _behaviour(records: dict[str, RecordPayload]) -> dict[str, Any]:
    """The past-record inputs. A type that is not ticked has no record."""
    unknown = set(records) - set(cra.BEHAVIOUR_FORM)
    if unknown:
        raise _problem(f"Unknown record type: {', '.join(sorted(unknown))}.")
    behaviour: dict[str, Any] = {}
    for data_type, fields in cra.BEHAVIOUR_FORM.items():
        record = records.get(data_type, RecordPayload())
        behaviour[BEHAVIOUR_INPUTS[data_type]["flag"]] = int(record.has_record)
        if not record.has_record:
            continue
        for column, label, kind, _ in fields:
            if column not in record.values:
                raise _problem(f"{cra.DATA_TYPE_NAMES[data_type]}: enter {label.lower()}.")
            value = float(record.values[column])
            if value < 0 or (kind == "percent" and value > 100):
                raise _problem(f"{cra.DATA_TYPE_NAMES[data_type]}: {label} is out of range.")
            behaviour[column] = value / 100 if kind == "percent" else value
    return behaviour


def _raw(payload: ApplicantPayload) -> dict[str, Any]:
    if payload.loan_type not in LOAN_TYPES:
        raise _problem(f"Unknown loan type: {payload.loan_type}.")
    if payload.income_type not in INCOME_TYPES:
        raise _problem(f"Unknown income type: {payload.income_type}.")
    if payload.family not in FAMILY_STATES:
        raise _problem(f"Unknown family status: {payload.family}.")
    rate = np.nan if payload.interest_rate is None else payload.interest_rate / 100
    return cra.application_raw(
        loan_type=payload.loan_type,
        requested_credit=payload.requested_credit,
        instalment=payload.instalment,
        term=payload.term,
        goods_price=np.nan if payload.goods_price is None else payload.goods_price,
        down_payment=payload.down_payment,
        rate=rate,
        offered=payload.pre_offered,
        income=payload.income,
        income_type=payload.income_type,
        family=payload.family,
        employment_known=payload.employment_known,
        years_employed=payload.years_employed,
        behaviour=_behaviour(payload.records),
    )


def _debts(payload: ApplicantPayload) -> dict[str, Any]:
    debts = payload.debts.model_dump()
    if debts["credit_history"] not in CREDIT_HISTORY:
        raise _problem(f"Unknown credit record: {debts['credit_history']}.")
    return debts


def _assessment(payload: ApplicantPayload) -> dict[str, Any]:
    """Score the application, reusing the result for the same answers."""
    raw, debts = _raw(payload), _debts(payload)
    errors, _ = cra._validate_application(raw)
    if errors:
        raise HTTPException(status_code=422, detail={"errors": errors})
    models = _models()
    key = payload.model_dump_json(
        include=set(ApplicantPayload.model_fields) - {"applicant_reference"}
    )
    with _RESULT_LOCK:
        if key in _RESULTS:
            _RESULTS.move_to_end(key)
            return _RESULTS[key]
    cache: dict[str, Any] = {}
    try:
        result = cra.assess_application(raw, debts, models, cache)
        bundle = result["bundle"]
        counterfactuals = (
            cr24_counterfactuals(bundle, raw) if result["probability"] >= result["threshold"] else []
        )
    except (ValueError, KeyError, OSError) as exc:
        raise _problem(f"Could not assess this application: {exc}") from exc
    entry = {"raw": raw, "debts": debts, "result": result, "counterfactuals": counterfactuals}
    with _RESULT_LOCK:
        _RESULTS[key] = entry
        while len(_RESULTS) > _KEEP_RESULTS:
            _RESULTS.popitem(last=False)
    return entry


# Response pieces ----------------------------------------------------------------


def _reason_list(table: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "feature": row.Feature,
            "reason": row.Reason,
            "points": float(row.Points),
            "type": row.Type,
            "stable_in": int(row.Stable_in),
            "stability": row.Stability,
        }
        for row in table.itertuples()
    ]


def _reasons(result: dict[str, Any]) -> dict[str, Any] | None:
    reasons = result["reasons"]
    if reasons is None:
        return None
    change = float(reasons["Points"].sum())
    (_, raises), (_, lowers) = cra._split_reasons(reasons)
    shown = set(raises["Feature"]) | set(lowers["Feature"])
    by_type = reasons.groupby("Type")["Points"].sum()
    by_type = by_type[by_type.abs() >= 0.05].sort_values()
    visible = reasons[reasons["Points"].abs() >= 0.05]
    return {
        "typical": result["probability"] * 100 - change,
        "change": change,
        "raises": _reason_list(raises),
        "lowers": _reason_list(lowers),
        "by_type": [{"type": name, "points": float(value)} for name, value in by_type.items()],
        "all": _reason_list(visible),
        "personal_note": bool(cra.PERSONAL_FEATURES & shown),
    }


def _option(option: dict[str, Any], threshold: float) -> dict[str, Any]:
    return {
        "parameter": option["parameter"],
        "feature_name": option["feature_name"],
        "current_value": float(option["current_value"]),
        "suggested_value": float(option["suggested_value"]),
        "new_probability": float(option["new_probability"]),
        "new_level": cr_risk_level(float(option["new_probability"]), threshold),
        "form_changes": {
            FORM_FIELDS[column]: float(value)
            for column, value in option["changes"].items()
            if column in FORM_FIELDS
        },
    }


def _high_estimate_note(bundle: dict[str, Any], probability: float) -> str | None:
    if probability < cra.RELIABLE_UP_TO:
        return None
    return cra._high_estimate_note(bundle).replace("**", "")


def _summary(entry: dict[str, Any], payload: ApplicantPayload, decision: str, notes: str) -> pd.DataFrame:
    submission = {
        "reference": payload.applicant_reference or "Applicant",
        "assessed_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "additional_information": entry["debts"],
    }
    result = entry["result"]
    return cra._build_summary(
        entry["raw"], submission, cra.result_rows(result), result["reasons"],
        result["checks"], decision, notes,
    )


def _file_name(payload: ApplicantPayload) -> str:
    import re

    return re.sub(r"[^\w-]+", "_", payload.applicant_reference).strip("_") or "applicant"


# Applicant endpoints ------------------------------------------------------------


@router.get("/datasets")
def list_datasets() -> dict[str, Any]:
    return {"datasets": [DATASET]}


@router.get("/applicant/schema")
def get_applicant_schema() -> dict[str, Any]:
    """Everything the React form needs to ask for an application."""
    cutoff = HIGHER_RISK_CUTOFF
    return {
        "loan_types": [
            {
                "label": label,
                "code": code,
                "has_goods_price": code != "CAL",
                "has_interest_rate": code != "REL",
                "default_rate": 42.0 if code == "CAL" else 0.0,
            }
            for label, (code, _, _) in LOAN_TYPES.items()
        ],
        "income_types": list(INCOME_TYPES),
        "not_employed": [label for label, code in INCOME_TYPES.items() if code in NOT_EMPLOYED],
        "family_states": list(FAMILY_STATES),
        "records": [
            {
                "data_type": data_type,
                "name": cra.DATA_TYPE_NAMES[data_type],
                "help": cra.BEHAVIOUR_HELP[data_type],
                "fields": [
                    {"column": column, "label": label, "kind": kind, "default": default}
                    for column, label, kind, default in fields
                ],
            }
            for data_type, fields in cra.BEHAVIOUR_FORM.items()
        ],
        "credit_history": CREDIT_HISTORY,
        "decisions": list(cra.OFFICER_DECISIONS),
        "defaults": DEFAULTS,
        "hints": HINTS,
        "levels": {"average_from": 0.7 * cutoff, "higher_from": cutoff},
        "suggestion_advice": cra.SUGGESTION_ADVICE,
    }


@router.post("/applicant/assess")
def assess_applicant(payload: ApplicantPayload) -> dict[str, Any]:
    entry = _assessment(payload)
    result, raw = entry["result"], entry["raw"]
    bundle, threshold = result["bundle"], result["threshold"]
    probability = result["probability"]
    options = []
    if result["burden_option"] is not None:
        options.append({**_option(result["burden_option"], threshold), "removes_serious": True})
    options += [{**_option(o, threshold), "removes_serious": False} for o in entry["counterfactuals"]]
    reference = payload.applicant_reference or "Applicant"
    recommendation = RECOMMENDATION_CODES[result["suggestion"]]
    return clean_value(
        {
            "applicant_reference": reference,
            "probability": probability,
            "probability_without": result["probability_without"],
            "threshold": threshold,
            "average_from": 0.7 * threshold,
            "level": result["level"],
            "level_without": result["level_without"],
            "suggestion": result["suggestion"],
            "suggestion_without": result["suggestion_without"],
            "suggestion_advice": cra.SUGGESTION_ADVICE[result["suggestion"]],
            "recommendation": recommendation,
            "serious": result["serious"],
            "warnings": result["other"],
            "evidence": result["evidence"],
            "high_estimate_note": _high_estimate_note(bundle, probability),
            "records_entered": result["entered"],
            "ratios": {
                "instalment_to_income": result["instalment_ratio"],
                "loan_to_income": result["loan_ratio"],
                "typical_instalment_to_income": float(bundle["ratios"]["instalment_to_income"][0]),
                "typical_loan_to_income": float(bundle["ratios"]["loan_to_income"][0]),
            },
            "reasons": _reasons(result),
            "reason_error": None if result["reason_error"] is None else str(result["reason_error"]),
            "options": options,
            "is_higher": probability >= threshold,
            "checks": result["checks"],
            "summary_rows": [
                {"Item": item, "Value": value}
                for item, value in _summary(entry, payload, cra.OFFICER_DECISIONS[0], "").itertuples(index=False)
            ],
            # The short summary the other components and the loan case read.
            # Amounts there are yearly, so the monthly amounts are multiplied by 12.
            "case_summary": {
                "probability": probability,
                "threshold": threshold,
                "recommendation": recommendation,
                "riskCategory": f"{result['level']} Risk",
                "requestedCredit": float(raw[LOAN]),
                "income": float(raw[INCOME]) * 12,
                "annuity": float(raw[INSTALMENT]) * 12,
                "affordabilityConcerns": result["serious"],
            },
        }
    )


@router.post("/applicant/simulate")
def simulate_applicant(payload: SimulationPayload) -> dict[str, Any]:
    if payload.sim_income <= 0:
        raise _problem("Income must be greater than zero.")
    entry = _assessment(payload)
    result = entry["result"]
    bundle, threshold = result["bundle"], result["threshold"]
    changed = {
        **entry["raw"],
        LOAN: float(payload.sim_requested_credit),
        INSTALMENT: float(payload.sim_instalment),
        INCOME: float(payload.sim_income),
        OCCUPATION_INCOME: float(payload.sim_income),
    }
    try:
        probability = cr24_predict(bundle, cr24_prepare_application(changed, bundle))
    except (KeyError, ValueError) as exc:
        raise _problem(f"These values could not be scored: {exc}") from exc
    return clean_value(
        {
            "original_probability": result["probability"],
            "simulated_probability": probability,
            "change_points": (probability - result["probability"]) * 100,
            "simulated_level": cr_risk_level(probability, threshold),
        }
    )


@router.post("/applicant/export/csv")
def export_applicant_csv(payload: ReportPayload) -> Response:
    summary = _summary(_assessment(payload), payload, payload.decision, payload.notes)
    return Response(
        content=summary.to_csv(index=False).encode("utf-8-sig"),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{_file_name(payload)}_credit_assessment.csv"'
        },
    )


@router.post("/applicant/export/pdf")
def export_applicant_pdf(payload: ReportPayload) -> Response:
    summary = _summary(_assessment(payload), payload, payload.decision, payload.notes)
    pdf = cra._build_pdf(summary)
    if pdf is None:
        raise HTTPException(status_code=501, detail="ReportLab is not installed, so the PDF is not available.")
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{_file_name(payload)}_credit_assessment.pdf"'
        },
    )


# Research endpoint --------------------------------------------------------------


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [clean_value(row) for row in frame.to_dict(orient="records")]


def _feature_names() -> dict[str, str]:
    table = read_csv_safe(DICTIONARY)
    return {} if table is None else dict(zip(table["feature"], table["name"]))


def _feature_type(feature: str) -> str:
    for prefix, name in PREFIX_TYPES.items():
        if feature.startswith(prefix):
            return name
    return "Application details"


def _data_type_results(changes: pd.DataFrame, stability: pd.DataFrame) -> dict[str, Any]:
    """The main result: each data type against the four checks."""
    means = stability.groupby(["scenario", "borrower_type"])["top_10_overlap"].mean()
    views: dict[str, Any] = {}
    for design, prefix, reference in (
        ("add", "conventional + ", "conventional"),
        ("remove", "without ", "full"),
    ):
        chosen = changes[(changes["model"] == MAIN_MODEL) & changes["scenario"].str.startswith(prefix)]
        for borrower in BORROWERS:
            def change(measure: str) -> pd.DataFrame:
                return chosen[chosen["measure"] == measure].set_index("data_type")

            auc, ece = change(f"roc_auc_{borrower}"), change(f"ece_{borrower}")
            fpr, gap = change(f"fpr_{borrower}"), change("thin_file_fpr_gap")
            name = BORROWER_TYPE_NAMES[borrower]
            rows = []
            for data_type, label in DATA_TYPES.items():
                scenario = auc.loc[data_type, "scenario"]
                rows.append(
                    {
                        "data_type": label,
                        "roc_auc": auc.loc[data_type, "difference"],
                        "roc_auc_low": auc.loc[data_type, "lower"],
                        "roc_auc_high": auc.loc[data_type, "upper"],
                        "calibration_error": ece.loc[data_type, "difference"],
                        "wrongly_flagged_points": fpr.loc[data_type, "difference"] * 100,
                        "thin_file_gap_points": gap.loc[data_type, "difference"] * 100,
                        "same_top_10": means.loc[(scenario, name)],
                        "stability_change": means.loc[(scenario, name)] - means.loc[(reference, name)],
                    }
                )
            views[f"{borrower}:{design}"] = _records(pd.DataFrame(rows))
    return views


def _reliability(levels: pd.DataFrame, form: pd.DataFrame, study: pd.DataFrame, bins: pd.DataFrame) -> dict[str, Any]:
    levels = levels[levels["model"].str.startswith("With past")]
    everyone = levels[levels["borrower_type"] == "All"].set_index("level")
    total, difficulty = everyone["applicants"].sum(), everyone["recorded_difficulty"].sum()
    higher = everyone.loc["Higher"]

    def per_thousand(value: float) -> int:
        return round(1000 * value / total)

    form_rows = [
        {
            "model": model,
            "all": rows.set_index("borrower_type").loc["All test applicants", "roc_auc"],
            "thin_file": rows.set_index("borrower_type").loc["Thin-file", "roc_auc"],
            "with_record": rows.set_index("borrower_type").loc["With bureau record", "roc_auc"],
        }
        for model, rows in form.groupby("model", sort=False)
    ]
    full = study[(study["model"] == MAIN_MODEL) & (study["scenario"] == "full")].iloc[0]
    form_rows.append(
        {
            "model": "Research model with everything",
            "all": full["roc_auc"],
            "thin_file": full["roc_auc_thin_file"],
            "with_record": full["roc_auc_with_record"],
        }
    )
    models = study[study["scenario"].isin(FEATURE_SETS)]
    four = [
        {
            "model": row["model"],
            "features": FEATURE_SETS[row["scenario"]],
            **{
                f"{measure}_{borrower}": row[f"{measure}_{borrower}"]
                for measure in ("roc_auc", "brier", "ece")
                for borrower in BORROWERS
            },
        }
        for _, row in models.iterrows()
    ]
    order = list(FEATURE_SETS.values())
    four.sort(key=lambda r: (order.index(r["features"]), r["model"]))
    calibration = {
        scenario: _records(
            bins[
                (bins["model"] == MAIN_MODEL)
                & (bins["scenario"] == scenario)
                & (bins["applicants"] >= 100)
            ][["borrower_type", "mean_predicted", "observed_rate", "applicants"]]
        )
        for scenario in FEATURE_SETS
    }
    return {
        "levels": _records(levels[["level", "borrower_type", "applicants", "recorded_difficulty", "difficulty_rate"]]),
        "cutoff": float(levels["higher_risk_cutoff"].iloc[0]),
        "test_applicants": int(total),
        "per_thousand": {
            "difficulty": per_thousand(difficulty),
            "flagged_higher": per_thousand(higher["applicants"]),
            "higher_with_difficulty": per_thousand(higher["recorded_difficulty"]),
            "higher_without_difficulty": per_thousand(higher["applicants"] - higher["recorded_difficulty"]),
            "missed": per_thousand(difficulty - higher["recorded_difficulty"]),
        },
        "form_models": _records(pd.DataFrame(form_rows)),
        "four_models": [clean_value(row) for row in four],
        "calibration": calibration,
    }


def _fairness(groups: pd.DataFrame, changes: pd.DataFrame) -> dict[str, Any]:
    chosen = groups[(groups["model"] == MAIN_MODEL) & groups["enough_rows"].astype(bool)]
    rates: dict[str, Any] = {}
    for scenario in FEATURE_SETS:
        for view, (attribute, scope, _) in FAIRNESS_VIEWS.items():
            part = chosen[
                (chosen["scenario"] == scenario)
                & (chosen["attribute"] == attribute)
                & (chosen["scope"] == scope)
            ].copy()
            part["group"] = part["group"].astype(str).replace(GENDERS)
            if attribute == "age":
                part = part.sort_values("group")
            rates[f"{scenario}:{view}"] = _records(
                part[["group", "applicants", "false_positive_rate", "true_positive_rate"]]
            )
    added = changes[
        (changes["model"] == MAIN_MODEL)
        & changes["scenario"].str.startswith("conventional + ")
        & changes["measure"].isin(GAP_MEASURES)
    ]
    gaps = []
    for data_type, label in DATA_TYPES.items():
        part = added[added["data_type"] == data_type].set_index("measure")
        gaps.append(
            {
                "data_type": label,
                **{
                    measure: {
                        "difference": part.loc[measure, "difference"] * 100,
                        "lower": part.loc[measure, "lower"] * 100,
                        "upper": part.loc[measure, "upper"] * 100,
                    }
                    for measure in GAP_MEASURES
                },
            }
        )
    return {
        "views": {key: label for key, (_, _, label) in FAIRNESS_VIEWS.items()},
        "rates": rates,
        "gap_measures": GAP_MEASURES,
        "gap_changes": [clean_value(row) for row in gaps],
    }


def _explanations(importance: pd.DataFrame, stability: pd.DataFrame) -> dict[str, Any]:
    names = _feature_names()
    full = importance[(importance["model"] == MAIN_MODEL) & (importance["scenario"] == "full")].copy()
    full["type"] = full["feature"].map(_feature_type)
    shares = full.pivot_table(index="feature", columns="borrower_type", values="share_of_total", aggfunc="sum")
    top = full.groupby("feature")["share_of_total"].mean().nlargest(12).index
    top_rows = [
        {
            "feature": feature,
            "label": names.get(feature, feature.replace("_", " ").capitalize()),
            "type": _feature_type(feature),
            "thin_file": shares.loc[feature, "thin-file"] * 100,
            "with_record": shares.loc[feature, "with bureau record"] * 100,
        }
        for feature in top
    ]
    by_type = full.pivot_table(index="type", columns="borrower_type", values="share_of_total", aggfunc="sum")
    type_rows = [
        {"type": name, "thin_file": row["thin-file"] * 100, "with_record": row["with bureau record"] * 100}
        for name, row in by_type.sort_values("thin-file", ascending=False).iterrows()
    ]
    summary = stability.groupby(["scenario", "borrower_type"])[["rank_correlation", "top_10_overlap"]].mean()
    stability_rows = []
    for scenario in [*FEATURE_SETS, *(f"conventional + {t}" for t in DATA_TYPES)]:
        label = FEATURE_SETS.get(scenario) or "Add " + DATA_TYPES[scenario.removeprefix("conventional + ")].lower()
        stability_rows.append(
            {
                "features": label,
                "thin_file_ranking": summary.loc[(scenario, "thin-file"), "rank_correlation"],
                "thin_file_top_10": summary.loc[(scenario, "thin-file"), "top_10_overlap"],
                "with_record_ranking": summary.loc[(scenario, "with bureau record"), "rank_correlation"],
                "with_record_top_10": summary.loc[(scenario, "with bureau record"), "top_10_overlap"],
            }
        )
    return {
        "top_features": [clean_value(row) for row in top_rows],
        "type_shares": [clean_value(row) for row in type_rows],
        "stability": [clean_value(row) for row in stability_rows],
    }


@router.get("/research")
def get_research() -> dict[str, Any]:
    """The saved study results for the four research views."""
    files = {
        "changes": STUDY_DIR / "paired_differences.csv",
        "stability": STUDY_DIR / "explanation_stability.csv",
        "study": STUDY_DIR / "metrics.csv",
        "bins": STUDY_DIR / "calibration_by_group.csv",
        "groups": STUDY_DIR / "fairness_by_group.csv",
        "importance": STUDY_DIR / "shap_importance.csv",
        "levels": FORM_DIR / "risk_levels.csv",
        "form": FORM_DIR / "metrics.csv",
    }
    tables = {name: read_csv_safe(path) for name, path in files.items()}
    missing = [str(files[name].relative_to(PROJECT_ROOT)) for name, table in tables.items() if table is None]
    if missing:
        raise HTTPException(
            status_code=503,
            detail={"message": "These results have not been generated yet.", "missing": missing},
        )
    study = tables["study"]
    full = study[(study["model"] == MAIN_MODEL) & (study["scenario"] == "full")].iloc[0]
    conventional = study[(study["model"] == MAIN_MODEL) & (study["scenario"] == "conventional")].iloc[0]
    form = tables["form"].set_index(["model", "borrower_type"])
    counts = form.xs("With past records", level="model")
    return clean_value(
        {
            "dataset": DATASET,
            "headline": {
                "test_applicants": int(counts.loc["All test applicants", "applicants"]),
                "thin_file_applicants": int(counts.loc["Thin-file", "applicants"]),
                "thin_file_difficulty": int(counts.loc["Thin-file", "recorded_difficulty"]),
                "full_roc_auc": full["roc_auc"],
                "full_roc_auc_thin_file": full["roc_auc_thin_file"],
                "full_roc_auc_with_record": full["roc_auc_with_record"],
                "conventional_roc_auc_thin_file": conventional["roc_auc_thin_file"],
                "conventional_roc_auc_with_record": conventional["roc_auc_with_record"],
            },
            "data_types": _data_type_results(tables["changes"], tables["stability"]),
            "reliability": _reliability(tables["levels"], tables["form"], study, tables["bins"]),
            "fairness": _fairness(tables["groups"], tables["changes"]),
            "explanations": _explanations(tables["importance"], tables["stability"]),
            "report_markdown": read_text_safe(REPORT),
        }
    )
