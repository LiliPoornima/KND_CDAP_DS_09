"""FastAPI routes for Component 04B (Financial Well-being & Capability)."""

from __future__ import annotations

from datetime import date
from typing import Any

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel

from backend.src.financial_capability import fc_predictor
from backend.src.financial_capability.fc_capability_rules import (
    RULES,
    extract_resilience_indicators,
    generate_officer_guidance,
    generate_officer_questions,
    identify_capability_gaps,
    identify_capability_strengths,
)
from backend.src.financial_capability.fc_config import (
    ADMIN_FIELDS,
    CLASS_NAMES,
    FEATURE_SPEC_BY_NAME,
    FEATURE_SPECS,
    FWB_SCALE_ITEMS,
    GROUP_CONTEXT,
    OUTCOME_ADJACENT_FIELDS,
    SENSITIVE_FIELDS,
)
from backend.src.financial_capability.fc_explainability import (
    FeatureExplainer,
    describe_local_explanation,
)
from backend.src.financial_capability.fc_feature_selection import data_dictionary
from backend.src.financial_capability.fc_predictor import (
    InvalidResponseError,
    predict_assessment,
    validate_response,
)
from backend.src.financial_capability.fc_what_if import CHANGEABLE_FEATURES, run_what_if
from frontend.api.utils import clean_value, df_to_records
from frontend.financial_capability.constants import (
    BANK_LOAN_NOTICE,
    COMPONENT_SUBTITLE,
    COMPONENT_TITLE,
    DISCLAIMER,
    EXAMPLE_RESPONSE,
)
from frontend.financial_capability.pdf_report import (
    build_capability_assessment_pdf,
    build_capability_assessment_txt,
)

router = APIRouter(prefix="/api/financial-capability", tags=["financial-capability"])

_BUNDLE_CACHE: dict[str, Any] = {}


def _get_bundle_and_explainer():
    if not fc_predictor.artifacts_available():
        raise HTTPException(
            status_code=503,
            detail="Financial Capability model is not trained yet. Run training first.",
        )
    if "bundle" not in _BUNDLE_CACHE:
        bundle = fc_predictor.load_model_bundle()
        _BUNDLE_CACHE["bundle"] = bundle
        _BUNDLE_CACHE["explainer"] = FeatureExplainer(bundle.pipeline)
    return _BUNDLE_CACHE["bundle"], _BUNDLE_CACHE["explainer"]


def _serialize_spec(spec: Any) -> dict[str, Any]:
    options = [{"value": None, "label": "Not answered"}]
    for k, v in spec.options.items():
        options.append({"value": clean_value(k), "label": str(v)})
    return {
        "name": spec.name,
        "label": spec.label,
        "group": spec.group,
        "help": getattr(spec, "help", ""),
        "options": options,
    }


@router.get("/overview")
def get_overview() -> dict[str, Any]:
    bundle, _ = _get_bundle_and_explainer()
    return {
        "title": COMPONENT_TITLE,
        "subtitle": COMPONENT_SUBTITLE,
        "disclaimer": DISCLAIMER,
        "bank_loan_notice": BANK_LOAN_NOTICE,
        "metadata": clean_value(bundle.metadata),
    }


@router.get("/data-quality")
def get_data_quality() -> dict[str, Any]:
    bundle, _ = _get_bundle_and_explainer()
    dd = data_dictionary()
    return {
        "metadata": clean_value(bundle.metadata),
        "data_dictionary": df_to_records(dd),
        "excluded_groups": {
            "admin_fields": list(ADMIN_FIELDS),
            "fwb_scale_items": list(FWB_SCALE_ITEMS),
            "outcome_adjacent_fields": list(OUTCOME_ADJACENT_FIELDS),
            "sensitive_fields": list(SENSITIVE_FIELDS),
        },
    }


@router.get("/model-performance")
def get_model_performance() -> dict[str, Any]:
    bundle, _ = _get_bundle_and_explainer()
    return {
        "metadata": clean_value(bundle.metadata),
        "class_names": list(CLASS_NAMES),
    }


@router.get("/schema")
def get_schema() -> dict[str, Any]:
    capability_specs = [_serialize_spec(s) for s in FEATURE_SPECS if s.group != GROUP_CONTEXT]
    changeable_specs = [
        _serialize_spec(FEATURE_SPEC_BY_NAME[name])
        for name in CHANGEABLE_FEATURES
        if name in FEATURE_SPEC_BY_NAME
    ]
    example_capability = {
        s["name"]: EXAMPLE_RESPONSE.get(s["name"])
        for s in capability_specs
        if EXAMPLE_RESPONSE.get(s["name"]) is not None
    }
    return {
        "specs": capability_specs,
        "changeable_specs": changeable_specs,
        "example_response": clean_value(example_capability),
        "rules": clean_value([{"name": getattr(r, "name", str(r))} for r in RULES]) if RULES else [],
    }


class AssessmentPayload(BaseModel):
    response: dict[str, Any]


@router.post("/assess")
def assess_capability(payload: AssessmentPayload) -> dict[str, Any]:
    bundle, explainer = _get_bundle_and_explainer()
    cleaned_input = {k: v for k, v in payload.response.items() if v is not None}

    try:
        validated_df = validate_response(cleaned_input)
        pred = predict_assessment(bundle, cleaned_input)
    except InvalidResponseError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    row_dict = validated_df.iloc[0].to_dict()
    gaps = identify_capability_gaps(row_dict)
    strengths = identify_capability_strengths(row_dict)
    resilience = extract_resilience_indicators(row_dict)
    guidance = generate_officer_guidance(gaps)
    questions = generate_officer_questions(gaps, row_dict)

    local_exp = explainer.explain_individual(pred["row"])
    local_narrative = describe_local_explanation(local_exp, top_n=5)

    return {
        "prediction": {
            "predicted_class": pred["predicted_class"],
            "predicted_index": int(pred["predicted_index"]),
            "probabilities": clean_value(pred["probabilities"]),
            "confidence": float(pred["confidence"]),
            "low_confidence": bool(pred["low_confidence"]),
        },
        "gaps": clean_value(gaps),
        "strengths": clean_value(strengths),
        "resilience": clean_value(resilience),
        "guidance": clean_value(guidance),
        "questions": clean_value(questions),
        "local_explanation": {
            "class_name": local_exp["class_name"],
            "probability": float(local_exp["probability"]),
            "base_value": float(local_exp["base_value"]),
            "table": df_to_records(local_exp["table"]),
            "narrative": clean_value(local_narrative),
        },
        "global_importance": clean_value(bundle.metadata.get("global_importance", [])),
        "disclaimer": DISCLAIMER,
    }


class WhatIfPayload(BaseModel):
    response: dict[str, Any]
    changes: dict[str, Any]


@router.post("/what-if")
def simulate_what_if(payload: WhatIfPayload) -> dict[str, Any]:
    bundle, _ = _get_bundle_and_explainer()
    cleaned_input = {k: v for k, v in payload.response.items() if v is not None}
    cleaned_changes = {k: v for k, v in payload.changes.items() if v is not None}
    try:
        res = run_what_if(bundle, cleaned_input, cleaned_changes)
    except InvalidResponseError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "original": {
            "predicted_class": res["original"]["predicted_class"],
            "probabilities": clean_value(res["original"]["probabilities"]),
            "confidence": float(res["original"]["confidence"]),
        },
        "what_if": {
            "predicted_class": res["what_if"]["predicted_class"],
            "probabilities": clean_value(res["what_if"]["probabilities"]),
            "confidence": float(res["what_if"]["confidence"]),
        },
        "changes": clean_value(res["changes"]),
        "probability_change": clean_value(res["probability_change"]),
        "class_changed": bool(res["class_changed"]),
        "disclaimer": res.get("disclaimer", DISCLAIMER),
    }


def _build_export_inputs(payload: AssessmentPayload):
    bundle, explainer = _get_bundle_and_explainer()
    cleaned_input = {k: v for k, v in payload.response.items() if v is not None}
    try:
        validated_df = validate_response(cleaned_input)
        pred = predict_assessment(bundle, cleaned_input)
    except InvalidResponseError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    row_dict = validated_df.iloc[0].to_dict()
    gaps = identify_capability_gaps(row_dict)
    strengths = identify_capability_strengths(row_dict)
    resilience = extract_resilience_indicators(row_dict)
    guidance = generate_officer_guidance(gaps)
    questions = generate_officer_questions(gaps, row_dict)
    local_exp = explainer.explain_individual(pred["row"])
    shap_reasons = describe_local_explanation(local_exp, top_n=5)
    selected_model_name = str(bundle.metadata.get("selected_model", "XGBoost"))
    return (
        cleaned_input,
        pred,
        gaps,
        strengths,
        resilience,
        guidance,
        questions,
        shap_reasons,
        selected_model_name,
    )


@router.post("/export/pdf")
def export_capability_pdf(payload: AssessmentPayload) -> Response:
    (
        cleaned_input,
        pred,
        gaps,
        strengths,
        resilience,
        guidance,
        questions,
        shap_reasons,
        selected_model_name,
    ) = _build_export_inputs(payload)
    pdf_bytes = build_capability_assessment_pdf(
        response=cleaned_input,
        result=pred,
        gaps=gaps,
        shap_reasons=shap_reasons,
        assessment_date=date.today(),
        strengths=strengths,
        resilience_items=resilience,
        officer_questions=questions,
        officer_guidance=guidance,
        selected_model_name=selected_model_name,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="financial_wellbeing_assessment.pdf"'},
    )


@router.post("/export/txt")
def export_capability_txt(payload: AssessmentPayload) -> Response:
    (
        cleaned_input,
        pred,
        gaps,
        strengths,
        resilience,
        guidance,
        questions,
        shap_reasons,
        selected_model_name,
    ) = _build_export_inputs(payload)
    txt_content = build_capability_assessment_txt(
        response=cleaned_input,
        result=pred,
        gaps=gaps,
        shap_reasons=shap_reasons,
        assessment_date=date.today(),
        strengths=strengths,
        resilience_items=resilience,
        officer_questions=questions,
        officer_guidance=guidance,
        selected_model_name=selected_model_name,
    )
    return Response(
        content=txt_content.encode("utf-8"),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="financial_wellbeing_assessment.txt"'},
    )
