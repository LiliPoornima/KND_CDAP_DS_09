"""FastAPI routes for Component 02 (Digital Financial Inclusion)."""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel

from frontend.api.utils import (
    OUTPUTS_DIR,
    PROJECT_ROOT,
    clean_value,
    df_to_records,
    read_csv_safe,
    read_json_safe,
    read_text_safe,
)
from frontend.financial_inclusion import data_loader as loader
from frontend.financial_inclusion.constants import CLUSTER_IDS, CLUSTER_LABELS, CLUSTER_NAMES
from frontend.financial_inclusion.sections.gaps import build_gap_comparison, gap_insights
from frontend.financial_inclusion.sections.individual_assessment import (
    INPUT_LABELS,
    build_assessment_pdf,
)

router = APIRouter(prefix="/api/financial-inclusion", tags=["financial-inclusion"])

FI_OUTPUTS = OUTPUTS_DIR / "financial_inclusion"
DATA_REPORTS = FI_OUTPUTS / "reports" / "01_data_preparation"
DIMENSION_REPORTS = FI_OUTPUTS / "reports" / "02_dimension_creation"
CLUSTER_REPORTS = FI_OUTPUTS / "reports" / "03_clustering"
SUPERVISED_REPORTS = FI_OUTPUTS / "reports" / "04_supervised_learning"
SHAP_REPORTS = FI_OUTPUTS / "reports" / "05_shap_explainability"
TUNED_EXPERIMENT = FI_OUTPUTS / "experiments" / "supervised_tuning"
HELDOUT_EXPERIMENT = FI_OUTPUTS / "experiments" / "kmeans_heldout_validation"

_profiling_mod = import_module("backend.src.financial_inclusion.03_clustering.fi_individual_profiling")
profile_individual = _profiling_mod.profile_individual


@lru_cache(maxsize=1)
def _get_dataset() -> pd.DataFrame:
    return loader.load_final_dataset()


@router.get("/overview")
def get_overview() -> dict[str, Any]:
    try:
        df = _get_dataset()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    profiles = loader.calculate_cluster_profiles(df)
    dim_summary = loader.calculate_dimension_summary(df)
    profile_labels = read_json_safe(
        CLUSTER_REPORTS / "fi_clustering_profile_labels_5D_k5.json"
    )
    saved_profiles = (
        profile_labels.get("cluster_profiles", {})
        if isinstance(profile_labels, dict)
        else {}
    )
    if not isinstance(saved_profiles, dict):
        saved_profiles = {}
    profile_descriptions = {
        str(cluster_id): definition["description"]
        for cluster_id, definition in saved_profiles.items()
        if isinstance(definition, dict) and definition.get("description")
    }

    cluster_dist = []
    if "cluster_5d_k5" in df.columns:
        counts = df["cluster_5d_k5"].value_counts().sort_index()
        total = int(counts.sum()) or 1
        for cid, cnt in counts.items():
            cid_int = int(cid)
            cluster_dist.append({
                "cluster_id": cid_int,
                "name": CLUSTER_NAMES.get(cid_int, f"Cluster {cid_int}"),
                "label": CLUSTER_LABELS.get(cid_int, f"Cluster {cid_int}"),
                "count": int(cnt),
                "share": round(float(cnt) / total * 100.0, 2),
            })

    return {
        "row_count": int(len(df)),
        "economy_count": int(df["economy"].nunique()) if "economy" in df.columns else 0,
        "region_count": int(df["regionwb"].nunique()) if "regionwb" in df.columns else 0,
        "cluster_distribution": cluster_dist,
        "cluster_profiles": df_to_records(profiles),
        "dimension_summary": df_to_records(dim_summary),
        "cluster_names": {str(k): v for k, v in CLUSTER_NAMES.items()},
        "cluster_labels": {str(k): v for k, v in CLUSTER_LABELS.items()},
        "profile_descriptions": profile_descriptions,
    }


@router.get("/gaps")
def get_gaps(
    scope: str = Query("All respondents"),
    value: str | None = Query(None),
) -> dict[str, Any]:
    try:
        df = _get_dataset()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    economies = sorted(df["economy"].dropna().astype(str).unique().tolist()) if "economy" in df.columns else []
    regions = sorted(df["regionwb"].dropna().astype(str).unique().tolist()) if "regionwb" in df.columns else []

    if scope == "Economy" and value and "economy" in df.columns:
        selected = df[df["economy"].astype(str) == value]
        ref_label = f"Economy: {value}"
    elif scope == "Region" and value and "regionwb" in df.columns:
        selected = df[df["regionwb"].astype(str) == value]
        ref_label = f"Region: {value}"
    else:
        selected = df
        ref_label = "Pooled analytical sample"

    if selected.empty:
        selected = df

    comparison = build_gap_comparison(selected, df)
    insights = gap_insights(comparison)
    recommendations = loader.build_community_recommendations(
        comparison, reference_label="pooled analytical sample"
    )

    return {
        "scope": scope,
        "value": value,
        "reference_label": ref_label,
        "sample_size": int(len(selected)),
        "economies": economies,
        "regions": regions,
        "comparison": df_to_records(comparison),
        "insights": clean_value(insights),
        "recommendations": clean_value(recommendations),
    }


@router.get("/distribution")
def get_distribution(economy: str | None = Query(None)) -> dict[str, Any]:
    try:
        df = _get_dataset()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if "economy" not in df.columns or "cluster_5d_k5" not in df.columns:
        return {"economies": [], "economy_summary": [], "selected_economy": None}

    economies = sorted(df["economy"].dropna().astype(str).unique().tolist())
    grouped = (
        df.groupby(["economy", "cluster_5d_k5"], dropna=True)
        .size()
        .reset_index(name="count")
    )
    totals = grouped.groupby("economy")["count"].transform("sum")
    grouped["share"] = (grouped["count"] / totals * 100.0).round(2)
    grouped["cluster_name"] = grouped["cluster_5d_k5"].map(
        lambda c: CLUSTER_NAMES.get(int(c), f"Cluster {c}")
    )

    # Dominant cluster per economy
    idx = grouped.groupby("economy")["share"].idxmax()
    dominant = grouped.loc[idx, ["economy", "cluster_5d_k5", "cluster_name", "share"]].copy()
    if "economycode" in df.columns:
        codes = df[["economy", "economycode"]].drop_duplicates()
        dominant = dominant.merge(codes, on="economy", how="left")

    selected_econ = economy if economy in economies else (economies[0] if economies else None)
    econ_detail = (
        df_to_records(grouped[grouped["economy"] == selected_econ])
        if selected_econ
        else []
    )

    return {
        "economies": economies,
        "selected_economy": selected_econ,
        "dominant_by_economy": df_to_records(dominant),
        "selected_economy_clusters": econ_detail,
    }


@router.get("/subgroups")
def get_subgroups(region: str | None = Query(None)) -> dict[str, Any]:
    try:
        df = _get_dataset()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    regions = sorted(df["regionwb"].dropna().astype(str).unique().tolist()) if "regionwb" in df.columns else []
    selected_region = region if region in regions else (regions[0] if regions else None)

    dim_cols = [c for c in df.columns if c.startswith("score_")]
    if selected_region and "regionwb" in df.columns:
        sub = df[df["regionwb"].astype(str) == selected_region]
        means = {col: round(float(sub[col].mean()), 4) for col in dim_cols if col in sub.columns}
        sample_size = int(len(sub))
    else:
        means = {col: round(float(df[col].mean()), 4) for col in dim_cols if col in df.columns}
        sample_size = int(len(df))

    all_regions_means = []
    if "regionwb" in df.columns and dim_cols:
        reg_df = df.groupby("regionwb", as_index=False)[dim_cols].mean().round(4)
        all_regions_means = df_to_records(reg_df)

    return {
        "regions": regions,
        "selected_region": selected_region,
        "sample_size": sample_size,
        "dimension_means": means,
        "all_regions_means": all_regions_means,
    }


@router.get("/research")
def get_research_insights() -> dict[str, Any]:
    try:
        df = _get_dataset()
        dim_summary = loader.calculate_dimension_summary(df)
    except FileNotFoundError:
        dim_summary = None
    clustering_evidence = loader.load_clustering_evidence()

    return {
        "dataset_quality": {
            "preprocessing_report": read_json_safe(DATA_REPORTS / "fi_preprocessing_report.json"),
            "missingness": df_to_records(read_csv_safe(DATA_REPORTS / "fi_missingness_by_variable.csv")),
            "codebook_register": df_to_records(read_csv_safe(DATA_REPORTS / "fi_codebook_verification_register.csv")),
            "categorical_audit": df_to_records(read_csv_safe(DATA_REPORTS / "fi_categorical_response_audit.csv")),
        },
        "dimension_construction": {
            "summary": df_to_records(dim_summary),
            "country_coverage": df_to_records(read_csv_safe(DIMENSION_REPORTS / "fi_dimension_country_coverage.csv")),
            "scoring_policy_md": read_text_safe(PROJECT_ROOT / "docs" / "research" / "fi_dimension_scoring_policy.md"),
        },
        "clustering": {
            "profile_labels": read_json_safe(CLUSTER_REPORTS / "fi_clustering_profile_labels_5D_k5.json"),
            "evidence": clean_value(clustering_evidence),
        },
        "heldout_validation": {
            "metric_summary": df_to_records(read_csv_safe(HELDOUT_EXPERIMENT / "heldout_metric_summary.csv")),
            "metrics_by_seed": df_to_records(read_csv_safe(HELDOUT_EXPERIMENT / "heldout_metrics_by_seed.csv")),
            "profile_comparison": df_to_records(read_csv_safe(HELDOUT_EXPERIMENT / "dimension_profile_comparison_summary.csv")),
        },
        "supervised": {
            "baseline_metrics": df_to_records(loader.load_supervised_metrics()),
            "tuning_metrics": df_to_records(read_csv_safe(TUNED_EXPERIMENT / "metrics.csv")),
            "confusion_matrices": loader.load_supervised_confusion_matrices(),
            "classification_reports": loader.load_supervised_classification_reports(),
        },
        "shap": {
            "global_importance": df_to_records(read_csv_safe(SHAP_REPORTS / "fi_shap_global_importance.csv")),
            "local_explanations": df_to_records(read_csv_safe(SHAP_REPORTS / "fi_shap_local_explanations.csv")),
            "predictions": df_to_records(read_csv_safe(SHAP_REPORTS / "fi_shap_predictions.csv")),
            "validation_summary": read_json_safe(SHAP_REPORTS / "fi_shap_validation_summary.json"),
        },
    }


@router.get("/individual/schema")
def get_individual_schema() -> dict[str, Any]:
    return {
        "labels": INPUT_LABELS,
        "fields": [
            {
                "key": "con1",
                "label": INPUT_LABELS["con1"],
                "dimension": "Connectivity",
                "options": [
                    {"value": None, "label": "Not available"},
                    {"value": 1, "label": "Yes"},
                    {"value": 2, "label": "No"},
                ],
            },
            {
                "key": "internet_use",
                "label": INPUT_LABELS["internet_use"],
                "dimension": "Connectivity",
                "options": [
                    {"value": None, "label": "Not available"},
                    {"value": 1, "label": "Yes"},
                    {"value": 0, "label": "No"},
                ],
            },
            {
                "key": "account",
                "label": INPUT_LABELS["account"],
                "dimension": "Financial Access",
                "options": [
                    {"value": None, "label": "Not available"},
                    {"value": 1, "label": "Yes"},
                    {"value": 0, "label": "No"},
                ],
            },
            {
                "key": "anydigpayment",
                "label": INPUT_LABELS["anydigpayment"],
                "dimension": "Digital Financial Usage",
                "options": [
                    {"value": None, "label": "Not available"},
                    {"value": 1, "label": "Yes"},
                    {"value": 0, "label": "No"},
                ],
            },
            {
                "key": "con18",
                "label": INPUT_LABELS["con18"],
                "dimension": "Digital Safety",
                "options": [
                    {"value": None, "label": "Not available"},
                    {"value": 1, "label": "Yes"},
                    {"value": 2, "label": "No"},
                ],
            },
            {
                "key": "saved",
                "label": INPUT_LABELS["saved"],
                "dimension": "Financial Resilience",
                "options": [
                    {"value": None, "label": "Not available"},
                    {"value": 1, "label": "Yes"},
                    {"value": 0, "label": "No"},
                ],
            },
            {
                "key": "fin24a",
                "label": INPUT_LABELS["fin24a"],
                "dimension": "Financial Resilience",
                "options": [
                    {"value": None, "label": "Not available"},
                    {"value": 1, "label": "Very difficult"},
                    {"value": 2, "label": "Somewhat difficult"},
                    {"value": 3, "label": "Not difficult at all"},
                    {"value": 4, "label": "Don't know"},
                    {"value": 5, "label": "Prefer not to answer"},
                ],
            },
            {
                "key": "fin24b",
                "label": INPUT_LABELS["fin24b"],
                "dimension": "Financial Resilience",
                "options": [
                    {"value": None, "label": "Not available"},
                    {"value": 1, "label": "Less than 2 weeks"},
                    {"value": 2, "label": "About 1 month"},
                    {"value": 3, "label": "About 2 months"},
                    {"value": 4, "label": "More than 2 months"},
                    {"value": 5, "label": "Don't know"},
                    {"value": 6, "label": "Prefer not to answer"},
                ],
            },
        ],
    }


class IndividualInclusionPayload(BaseModel):
    con1: int | None = None
    internet_use: int | None = None
    account: int | None = None
    anydigpayment: int | None = None
    con18: int | None = None
    saved: int | None = None
    fin24a: int | None = None
    fin24b: int | None = None


@router.post("/individual/assess")
def assess_individual(payload: IndividualInclusionPayload) -> dict[str, Any]:
    entries = payload.model_dump()
    try:
        result = profile_individual(entries)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    profile = result.get("profile") or {}
    cluster_id = profile.get("cluster_id")
    shap_global = df_to_records(read_csv_safe(SHAP_REPORTS / "fi_shap_global_importance.csv"))
    if cluster_id is not None:
        shap_global = [row for row in shap_global if row.get("cluster_id") == cluster_id]
    else:
        shap_global = []
    return {
        "result": clean_value(result),
        "shap_global": shap_global,
    }


@router.post("/individual/export/pdf")
def export_individual_pdf(payload: IndividualInclusionPayload) -> Response:
    entries = payload.model_dump()
    try:
        result = profile_individual(entries)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if result.get("status") != "success":
        raise HTTPException(
            status_code=422,
            detail=result.get("message", "Complete all five dimensions before exporting PDF."),
        )
    pdf_bytes = build_assessment_pdf(result, entries, str(date.today()))
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="financial_inclusion_assessment.pdf"'},
    )
