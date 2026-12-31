"""FastAPI routes for Component 01 (Credit Risk Research) & Applicant Credit Assessment."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel

from backend.src.credit_risk.home_credit.prediction import (
    APPLICATION_FEATURES,
    cr_compute_home_credit_counterfactuals,
    cr_fit_home_credit_application_model,
    cr_prepare_home_credit_application,
    cr_predict_home_credit_application,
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
from frontend.components.credit_risk_assessment import (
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

router = APIRouter(prefix="/api/credit-risk", tags=["credit-risk"])

CREDIT_OUTPUT_ROOT = OUTPUTS_DIR / "credit_risk"

DATASETS: dict[str, dict[str, str]] = {
    "give_me_some_credit": {
        "key": "give_me_some_credit",
        "name": "Give Me Some Credit",
        "label": "Serious delinquency within two years",
        "geography": "Geography is not identified in the supplied competition files.",
        "comparison": "completion_run/model_comparison.csv",
        "metrics_dir": "completion_run",
        "explainability_dir": "completion_run",
        "resampling_dir": "completion_run",
        "ablation_dir": "completion_run",
        "limitations": (
            "The available fields support age and dependents subgroup reviews. "
            "The dataset does not include sex, race, or ethnicity fields."
        ),
    },
    "credit_card_default": {
        "key": "credit_card_default",
        "name": "Taiwan credit-card default",
        "label": "Next-month credit-card payment default",
        "geography": "Taiwan; the supplied dataset describes Taiwan cardholders.",
        "comparison": "completion_run/metrics/model_comparison.csv",
        "metrics_dir": "completion_run/metrics",
        "explainability_dir": "completion_run/explainability",
        "resampling_dir": "completion_run/explainability",
        "ablation_dir": "completion_run/metrics",
        "limitations": (
            "The audit uses the dataset's sex, age, education, and marital-status "
            "fields. These historical sample results do not represent all borrowers."
        ),
    },
    "home_credit": {
        "key": "home_credit",
        "name": "Home Credit",
        "label": "Payment difficulty on early installments of a sampled loan",
        "geography": "Geography is not established by the supplied competition files.",
        "comparison": "completion_run/metrics/model_comparison.csv",
        "metrics_dir": "completion_run/metrics",
        "explainability_dir": "completion_run/explainability",
        "resampling_dir": "completion_run/explainability",
        "ablation_dir": "completion_run/metrics",
        "limitations": (
            "The audit uses gender and age groups. The four XNA gender records "
            "are too few for a reliable standalone subgroup conclusion."
        ),
    },
}


@lru_cache(maxsize=1)
def _get_home_credit_bundle() -> dict[str, Any]:
    prepared_dir = CREDIT_OUTPUT_ROOT / "home_credit" / "completion_run" / "prepared"
    if not (prepared_dir / "train_processed.csv").is_file():
        raise FileNotFoundError(
            f"Prepared Home Credit data not found at {prepared_dir}"
        )
    bundle = cr_fit_home_credit_application_model(str(prepared_dir))
    if "training_amount_ranges" not in bundle:
        train = pd.read_csv(
            prepared_dir / "train_processed.csv",
            usecols=list(APPLICATION_AMOUNT_COLUMNS),
        )
        bundle["training_amount_ranges"] = {
            col: {
                "lower_supported": float(train[col].quantile(0.01)),
                "upper_supported": float(train[col].quantile(0.99)),
            }
            for col in APPLICATION_AMOUNT_COLUMNS
        }
    return bundle


def _compute_local_shap(bundle: dict[str, Any], applicant: pd.DataFrame, top_n: int = 12) -> list[dict[str, Any]]:
    """Compute local permutation SHAP explanations on a 40-row background sample."""
    try:
        import shap

        prepared_dir = CREDIT_OUTPUT_ROOT / "home_credit" / "completion_run" / "prepared"
        bg = pd.read_csv(
            prepared_dir / "train_processed.csv",
            usecols=list(APPLICATION_FEATURES),
            nrows=40,
        )
        model = bundle["model"]

        def _predict_fn(x_arr: np.ndarray) -> np.ndarray:
            frame = pd.DataFrame(x_arr, columns=list(APPLICATION_FEATURES))
            return model.predict_proba(frame)[:, 1]

        explainer = shap.Explainer(_predict_fn, bg)
        shap_vals = explainer(applicant[list(APPLICATION_FEATURES)])
        values = np.asarray(shap_vals.values[0], dtype=float)
        rows = []
        for feat, val, raw_val in zip(APPLICATION_FEATURES, values, applicant[list(APPLICATION_FEATURES)].iloc[0]):
            rows.append({
                "feature": feat,
                "shap_value": float(val),
                "abs_shap": abs(float(val)),
                "feature_value": clean_value(raw_val),
                "direction": "Increases Risk" if val >= 0 else "Reduces Risk",
            })
        rows.sort(key=lambda r: r["abs_shap"], reverse=True)
        return rows[:top_n]
    except Exception:
        return []


@router.get("/datasets")
def list_datasets() -> dict[str, Any]:
    return {"datasets": list(DATASETS.values())}


@router.get("/dataset/{dataset_key}")
def get_dataset_research(dataset_key: str) -> dict[str, Any]:
    if dataset_key not in DATASETS:
        raise HTTPException(status_code=404, detail=f"Unknown dataset: {dataset_key}")

    ds = DATASETS[dataset_key]
    base = CREDIT_OUTPUT_ROOT / ds["key"]
    metrics_dir = base / ds["metrics_dir"]
    exp_dir = base / ds["explainability_dir"]
    resampling_dir = base / ds["resampling_dir"]
    ablation_dir = base / ds["ablation_dir"]

    comparison_df = read_csv_safe(base / ds["comparison"])
    manifest = read_json_safe(base / "completion_run" / "run_manifest.json")

    # Performance & Calibration
    perf_ci = {}
    cal_bins = {}
    for model_key in ("logistic_regression", "random_forest"):
        df_ci = read_csv_safe(metrics_dir / f"{model_key}_performance_confidence_intervals.csv")
        if df_ci is not None:
            perf_ci[model_key] = df_to_records(df_ci)
        df_bins = read_csv_safe(metrics_dir / f"{model_key}_calibration_bins.csv")
        if df_bins is not None:
            cal_bins[model_key] = df_to_records(df_bins)

    paired_ci = df_to_records(read_csv_safe(metrics_dir / "paired_model_comparison_confidence_intervals.csv"))
    sub_cal_metrics = df_to_records(read_csv_safe(metrics_dir / "subgroup_calibration_metrics.csv"))
    sub_cal_bins = df_to_records(read_csv_safe(metrics_dir / "subgroup_calibration_bins.csv"))
    sub_cal_ci = df_to_records(read_csv_safe(metrics_dir / "subgroup_calibration_confidence_intervals.csv"))

    # Fairness
    fairness_files: dict[str, Any] = {}
    if metrics_dir.is_dir():
        for p in sorted(metrics_dir.glob("*_fairness.csv")):
            fairness_files[p.stem] = df_to_records(read_csv_safe(p))
        for p in sorted(metrics_dir.glob("*_group_confidence_intervals.csv")):
            fairness_files[p.stem] = df_to_records(read_csv_safe(p))
        for p in sorted(metrics_dir.glob("*_gap_confidence_intervals.csv")):
            fairness_files[p.stem] = df_to_records(read_csv_safe(p))

    # Explainability
    global_shap_path = (
        base / "completion_run" / "global_shap_importance.csv"
        if dataset_key == "give_me_some_credit"
        else exp_dir / "random_forest_global_shap_importance.csv"
    )
    local_shap_path = (
        base / "completion_run" / "shap_attributions_sample.csv"
        if dataset_key == "give_me_some_credit"
        else exp_dir / "random_forest_shap_attributions_sample.csv"
    )
    stability_pair_path = (
        base / "completion_run" / "explanation_stability_pairwise.csv"
        if dataset_key == "give_me_some_credit"
        else exp_dir / "explanation_stability_pairwise.csv"
    )

    # Ablation
    ablation_summary = df_to_records(read_csv_safe(ablation_dir / "feature_ablation.csv"))
    ablation_paired_ci = df_to_records(
        read_csv_safe(ablation_dir / "feature_ablation_paired_comparison_confidence_intervals.csv")
    )
    ablation_sub_metrics = df_to_records(
        read_csv_safe(ablation_dir / "feature_ablation_subgroup_metrics.csv")
    )
    ablation_gap_ci = df_to_records(
        read_csv_safe(ablation_dir / "feature_ablation_paired_fairness_gap_confidence_intervals.csv")
    )
    ablation_sub_cal = df_to_records(
        read_csv_safe(metrics_dir / "feature_ablation_subgroup_calibration.csv")
    )
    ablation_sub_cal_bins = df_to_records(
        read_csv_safe(metrics_dir / "feature_ablation_subgroup_calibration_bins.csv")
    )

    report_md = read_text_safe(PROJECT_ROOT / "docs" / "research" / "credit_risk_final_report.md")

    return {
        "dataset": ds,
        "manifest": manifest,
        "model_comparison": df_to_records(comparison_df),
        "performance": {
            "confidence_intervals": perf_ci,
            "paired_comparison_ci": paired_ci,
            "calibration_bins": cal_bins,
            "subgroup_calibration_metrics": sub_cal_metrics,
            "subgroup_calibration_bins": sub_cal_bins,
            "subgroup_calibration_ci": sub_cal_ci,
        },
        "fairness": fairness_files,
        "explainability": {
            "global_shap": df_to_records(read_csv_safe(global_shap_path)),
            "stability_pairwise": df_to_records(read_csv_safe(stability_pair_path)),
            "subsample_summary": df_to_records(
                read_csv_safe(resampling_dir / "training_subsample_stability_summary.csv")
            ),
            "subsample_pairwise": df_to_records(
                read_csv_safe(resampling_dir / "training_subsample_stability_pairwise.csv")
            ),
            "local_shap_sample": df_to_records(read_csv_safe(local_shap_path)),
        },
        "ablation": {
            "summary": ablation_summary,
            "paired_ci": ablation_paired_ci,
            "subgroup_metrics": ablation_sub_metrics,
            "gap_ci": ablation_gap_ci,
            "subgroup_calibration": ablation_sub_cal,
            "subgroup_calibration_bins": ablation_sub_cal_bins,
        },
        "report_markdown": report_md,
    }


class ApplicantPayload(BaseModel):
    applicant_reference: str = ""
    income: float
    requested_credit: float
    annuity: float
    children: int = 0
    household: int = 1
    years_employed: float = 0.0
    contract: str
    income_type: str
    education: str
    family: str
    housing: str
    occupation: str = "Unknown / not reported"
    car: str = "No"
    property_owner: str = "No"
    additional_information_provided: bool = False
    monthly_debt: float | None = None
    outstanding_balance: float | None = None
    missed_payments: int | None = None
    credit_history: str | None = None
    credit_utilisation: float | None = None


def _payload_to_raw_df(payload: ApplicantPayload) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "AMT_INCOME_TOTAL": float(payload.income),
            "AMT_CREDIT": float(payload.requested_credit),
            "AMT_ANNUITY": float(payload.annuity),
            "AMT_GOODS_PRICE": np.nan,
            "CNT_CHILDREN": int(payload.children),
            "CNT_FAM_MEMBERS": int(payload.household),
            "DAYS_EMPLOYED": -float(payload.years_employed) * 365.25,
            "NAME_CONTRACT_TYPE": payload.contract,
            "NAME_INCOME_TYPE": payload.income_type,
            "NAME_EDUCATION_TYPE": payload.education,
            "NAME_FAMILY_STATUS": payload.family,
            "NAME_HOUSING_TYPE": payload.housing,
            "OCCUPATION_TYPE": None if payload.occupation == "Unknown / not reported" else payload.occupation,
            "FLAG_OWN_CAR": "Y" if payload.car == "Yes" else "N",
            "FLAG_OWN_REALTY": "Y" if payload.property_owner == "Yes" else "N",
        }
    ])


def _build_affordability(payload: ApplicantPayload) -> dict[str, Any]:
    monthly_income = payload.income / 12.0 if payload.income > 0 else 0.0
    monthly_installment = payload.annuity / 12.0
    loan_to_income = payload.requested_credit / payload.income if payload.income > 0 else 0.0
    installment_to_income = payload.annuity / payload.income if payload.income > 0 else 0.0
    monthly_share = (monthly_installment / monthly_income) if monthly_income > 0 else 0.0
    concerns = []
    if installment_to_income > 0.35:
        concerns.append("Annual installment exceeds 35% of gross annual income.")
    if loan_to_income > 4.0:
        concerns.append("Requested loan exceeds 4x gross annual income.")
    if payload.additional_information_provided and payload.monthly_debt is not None and monthly_income > 0:
        dti = (payload.monthly_debt + monthly_installment) / monthly_income
        if dti > 0.45:
            concerns.append(f"Combined debt-service ratio ({dti:.1%}) exceeds 45% of monthly income.")
    return {
        "monthly_income": round(monthly_income, 2),
        "monthly_installment": round(monthly_installment, 2),
        "loan_to_income_ratio": round(loan_to_income, 3),
        "installment_to_income_ratio": round(installment_to_income, 3),
        "monthly_installment_share": round(monthly_share, 3),
        "concerns": concerns,
    }


@router.get("/applicant/schema")
def get_applicant_schema() -> dict[str, Any]:
    return {
        "options": {
            "contract": ["Cash loans", "Revolving loans"],
            "income_type": [
                "Working",
                "Commercial associate",
                "Pensioner",
                "State servant",
                "Unemployed",
                "Businessman",
                "Student",
                "Maternity leave",
            ],
            "education": [
                "Secondary / secondary special",
                "Higher education",
                "Incomplete higher",
                "Lower secondary",
                "Academic degree",
            ],
            "family": [
                "Married",
                "Single / not married",
                "Civil marriage",
                "Separated",
                "Widow",
                "Unknown",
            ],
            "housing": [
                "House / apartment",
                "With parents",
                "Municipal apartment",
                "Rented apartment",
                "Office apartment",
                "Co-op apartment",
            ],
            "occupation": [
                "Unknown / not reported",
                "Laborers",
                "Sales staff",
                "Core staff",
                "Managers",
                "Drivers",
                "High skill tech staff",
                "Accountants",
                "Medicine staff",
                "Security staff",
                "Cooking staff",
                "Cleaning staff",
                "Private service staff",
                "Low-skill Laborers",
                "Waiters/barmen staff",
                "Secretaries",
                "Realty agents",
                "HR staff",
                "IT staff",
            ],
            "yes_no": ["No", "Yes"],
            "credit_history": [
                "No known adverse history",
                "Adverse history",
                "Unknown / not reported",
            ],
        }
    }


"""Applicant assessment endpoints that mirror frontend/components/credit_risk_assessment.py exactly.

Backend contracts (unchanged, read-only):
- cr_predict_home_credit_application(bundle, applicant) -> float
- bundle["threshold"] -> float
- cr_compute_home_credit_counterfactuals(bundle, raw) -> list[dict]
"""


def _local_shap_factors(bundle: dict[str, Any], applicant: pd.DataFrame) -> list[dict[str, Any]]:
    """Same permutation-SHAP procedure used by _render_shap_explanation in the Streamlit page."""
    try:
        import shap

        prepared_dir = CREDIT_OUTPUT_ROOT / "home_credit" / "completion_run" / "prepared"
        model = bundle["model"]
        background = pd.read_csv(
            prepared_dir / "train_processed.csv", usecols=APPLICATION_FEATURES
        ).sample(n=40, random_state=42)
        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]
        t_background = preprocessor.transform(background)
        t_applicant = preprocessor.transform(applicant)
        if hasattr(t_background, "toarray"):
            t_background = t_background.toarray()
            t_applicant = t_applicant.toarray()
        names = list(preprocessor.get_feature_names_out())

        def predict_probability(values: np.ndarray) -> np.ndarray:
            raw_p = classifier.predict_proba(values)[:, list(model.classes_).index(1)]
            clipped = np.clip(raw_p, 1e-6, 1 - 1e-6)
            logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
            return bundle["calibrator"].predict_proba(logits)[:, 1]

        explainer = shap.Explainer(
            predict_probability, t_background, algorithm="permutation", feature_names=names
        )
        shap_values = explainer(t_applicant, max_evals=2 * t_applicant.shape[1] + 1)

        contributions = dict.fromkeys(APPLICATION_FEATURES, 0.0)
        for name, contribution in zip(names, shap_values.values[0]):
            candidate = name.split("__", 1)[-1]
            source = next(
                (
                    f
                    for f in sorted(APPLICATION_FEATURES, key=len, reverse=True)
                    if candidate == f or candidate.startswith(f + "_")
                ),
                None,
            )
            if source is not None:
                contributions[source] += float(contribution)

        rows = [
            {
                "feature": FEATURE_LABELS.get(f, f),
                "feature_key": f,
                "shap_value": contributions[f],
                "abs_shap": abs(contributions[f]),
                "direction": "Increases Default Risk"
                if contributions[f] >= 0
                else "Decreases Default Risk",
            }
            for f in APPLICATION_FEATURES
        ]
        rows.sort(key=lambda r: r["abs_shap"], reverse=True)
        return rows[:7]
    except Exception:
        return []


def _additional_info(payload: "ApplicantPayload") -> dict[str, Any]:
    return {
        "provided": bool(payload.additional_information_provided),
        "monthly_debt": payload.monthly_debt,
        "outstanding_balance": payload.outstanding_balance,
        "missed_payments": payload.missed_payments,
        "credit_history": payload.credit_history or "Not reported",
        "credit_utilisation": payload.credit_utilisation,
    }


def _core_assessment(payload: "ApplicantPayload") -> dict[str, Any]:
    """Run the same steps as render_credit_risk_assessment(), without Streamlit."""
    try:
        bundle = _get_home_credit_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    raw = _payload_to_raw_df(payload)
    errors, warnings = _validate_application(raw)
    if errors:
        raise HTTPException(status_code=422, detail={"errors": errors, "warnings": warnings})

    if payload.additional_information_provided and any(
        v is None
        for v in (
            payload.monthly_debt,
            payload.outstanding_balance,
            payload.missed_payments,
            payload.credit_utilisation,
        )
    ):
        raise HTTPException(
            status_code=422,
            detail="Complete the optional debt and credit-history fields, or uncheck that section.",
        )

    try:
        range_warnings = _out_of_training_range(raw, bundle)
        applicant = cr_prepare_home_credit_application(raw)
        probability = float(cr_predict_home_credit_application(bundle, applicant))
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(
            status_code=422, detail=f"Could not assess this application: {exc}"
        ) from exc

    threshold = float(bundle["threshold"])
    decision, decision_text = _evaluate_loan_recommendation(probability, threshold)
    risk_tier, _color = _classify_risk_category(probability, threshold)

    summary = _build_summary(
        raw,
        applicant,
        probability,
        f"{decision} ({'Give Loan' if decision == 'YES' else 'Do Not Give Loan'})",
        risk_tier,
        threshold,
        payload.applicant_reference or "Applicant",
        _additional_info(payload),
    )
    return {
        "bundle": bundle,
        "raw": raw,
        "applicant": applicant,
        "probability": probability,
        "threshold": threshold,
        "decision": decision,
        "decision_text": decision_text,
        "risk_tier": risk_tier,
        "warnings": list(warnings) + list(range_warnings),
        "summary": summary,
    }


@router.post("/applicant/assess")
def assess_applicant(payload: ApplicantPayload) -> dict[str, Any]:
    core = _core_assessment(payload)

    counterfactuals: list[dict[str, Any]] = []
    if core["decision"] == "NO":
        try:
            counterfactuals = clean_value(
                cr_compute_home_credit_counterfactuals(core["bundle"], core["raw"])
            ) or []
        except Exception:
            counterfactuals = []

    summary_df = core["summary"].copy()
    summary_df["Value"] = summary_df["Value"].astype(str)

    return {
        "applicant_reference": payload.applicant_reference or "Applicant",
        "probability": core["probability"],
        "threshold": core["threshold"],
        "recommendation": core["decision"],
        "recommendation_text": core["decision_text"],
        "risk_category": core["risk_tier"],
        "warnings": core["warnings"],
        "affordability": _build_affordability(payload),
        "shap_factors": _local_shap_factors(core["bundle"], core["applicant"]),
        "counterfactuals": counterfactuals,
        "summary_rows": df_to_records(summary_df),
        "model_metrics": clean_value(core["bundle"].get("test_metrics", {})),
    }


class SimulationPayload(ApplicantPayload):
    sim_credit: float
    sim_annuity: float
    sim_income: float
    sim_property: str


@router.post("/applicant/simulate")
def simulate_applicant(payload: SimulationPayload) -> dict[str, Any]:
    try:
        bundle = _get_home_credit_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    orig_raw = _payload_to_raw_df(payload)
    orig_prob = float(
        cr_predict_home_credit_application(bundle, cr_prepare_home_credit_application(orig_raw))
    )

    sim_raw = orig_raw.copy()
    sim_raw.loc[0, "AMT_CREDIT"] = float(payload.sim_credit)
    sim_raw.loc[0, "AMT_ANNUITY"] = float(payload.sim_annuity)
    sim_raw.loc[0, "AMT_INCOME_TOTAL"] = float(payload.sim_income)
    sim_raw.loc[0, "FLAG_OWN_REALTY"] = "Y" if payload.sim_property == "Yes" else "N"
    try:
        sim_prob = float(
            cr_predict_home_credit_application(bundle, cr_prepare_home_credit_application(sim_raw))
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    threshold = float(bundle["threshold"])
    sim_rec, sim_text = _evaluate_loan_recommendation(sim_prob, threshold)
    sim_cat, _ = _classify_risk_category(sim_prob, threshold)
    return {
        "original_probability": orig_prob,
        "simulated_probability": sim_prob,
        "probability_delta": sim_prob - orig_prob,
        "threshold": threshold,
        "simulated_recommendation": sim_rec,
        "simulated_recommendation_text": sim_text,
        "simulated_risk_category": sim_cat,
    }


@router.post("/applicant/export/csv")
def export_applicant_csv(payload: ApplicantPayload) -> Response:
    core = _core_assessment(payload)
    ref = (payload.applicant_reference or "Applicant").replace(" ", "_")
    return Response(
        content=core["summary"].to_csv(index=False).encode("utf-8-sig"),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{ref}_credit_assessment.csv"'},
    )


@router.post("/applicant/export/pdf")
def export_applicant_pdf(payload: ApplicantPayload) -> Response:
    core = _core_assessment(payload)
    pdf_bytes = _build_pdf(core["summary"])
    if pdf_bytes is None:
        raise HTTPException(status_code=501, detail="ReportLab is not installed; PDF export unavailable.")
    ref = (payload.applicant_reference or "Applicant").replace(" ", "_")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{ref}_credit_assessment.pdf"'},
    )
