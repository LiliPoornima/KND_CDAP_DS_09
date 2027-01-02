"""Streamlit-free Financial Inclusion helpers used by the FastAPI routes.

Extracted verbatim from the retired Streamlit sections
(frontend/financial_inclusion/sections/common.py, subgroups.py, gaps.py and
individual_assessment.py). Only pure data/report functions are kept.
"""

from __future__ import annotations

from datetime import date
from html import escape
from importlib import import_module
from io import BytesIO
from pathlib import Path
import sys
from typing import Any

import pandas as pd

from frontend.api import fi_data_loader as loader
from frontend.api.fi_constants import CLUSTER_IDS, CLUSTER_LABELS


def dimension_means(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{"Dimension": loader.DIMENSION_LABELS[c], "Mean score": pd.to_numeric(df[c], errors="coerce").mean(), "Valid respondents": int(pd.to_numeric(df[c], errors="coerce").notna().sum())} for c in loader.DIMENSION_COLUMNS])


AGE_BANDS = ("15–24", "25–34", "35–44", "45–54", "55–64", "65+")


AGE_BINS = (15, 25, 35, 45, 55, 65, float("inf"))


DEMOGRAPHICS = {"age": "Age band", "regionwb": "World Bank region"}


VERIFIED_REGION_CATEGORIES = (
    "East Asia & Pacific (excluding high income)",
    "Europe & Central Asia (excluding high income)",
    "High income",
    "Latin America & Caribbean (excluding high income)",
    "Middle East & North Africa (excluding high income)",
    "South Asia",
    "Sub-Saharan Africa (excluding high income)",
)


def demographic_profile_distribution(
    df: pd.DataFrame,
    column: str,
) -> tuple[pd.DataFrame, int]:
    """Build profile shares within verified demographic categories."""
    if column not in DEMOGRAPHICS:
        raise ValueError(f"Unsupported demographic field: {column}")
    if column not in df.columns or "cluster_id" not in df.columns:
        raise ValueError("The selected demographic field or saved profile labels are unavailable.")

    clusters = pd.to_numeric(df["cluster_id"], errors="coerce")
    if (
        clusters.isna().any()
        or not clusters.isin(CLUSTER_IDS).all()
        or not clusters.eq(clusters.round()).all()
    ):
        raise ValueError("Demographic analysis requires valid saved profile labels.")

    if column == "age":
        ages = pd.to_numeric(df[column], errors="coerce")
        valid = ages.notna() & ages.ge(AGE_BINS[0]) & ages.lt(float("inf"))
        categories = pd.cut(
            ages.loc[valid],
            bins=AGE_BINS,
            labels=AGE_BANDS,
            right=False,
        )
        category_values = pd.Series(
            categories.astype(str).to_numpy(),
            index=df.index[valid],
            name="Category",
        )
    else:
        valid = df[column].notna() & df[column].isin(VERIFIED_REGION_CATEGORIES)
        category_values = df.loc[valid, column].rename("Category")

    prepared = pd.DataFrame(
        {
            "Category": category_values,
            "cluster_id": clusters.loc[valid].astype(int),
        }
    )
    excluded = len(df) - len(prepared)
    if prepared.empty:
        return (
            pd.DataFrame(
                columns=[
                    "Category",
                    "cluster_id",
                    "Profile",
                    "Respondents",
                    "Category respondents",
                    "Share within category (%)",
                ]
            ),
            excluded,
        )

    if column == "age":
        category_order = [band for band in AGE_BANDS if band in set(prepared["Category"])]
    else:
        category_order = sorted(prepared["Category"].unique(), key=str.casefold)

    counts = (
        prepared.groupby(["Category", "cluster_id"], observed=True)
        .size()
        .reindex(
            pd.MultiIndex.from_product(
                [category_order, CLUSTER_IDS],
                names=["Category", "cluster_id"],
            ),
            fill_value=0,
        )
        .rename("Respondents")
        .reset_index()
    )
    counts["Category respondents"] = counts.groupby("Category")[
        "Respondents"
    ].transform("sum")
    counts["Share within category (%)"] = (
        counts["Respondents"] / counts["Category respondents"] * 100
    )
    counts["Profile"] = counts["cluster_id"].map(CLUSTER_LABELS)
    return counts, excluded


def build_gap_comparison(selected: pd.DataFrame, pooled: pd.DataFrame) -> pd.DataFrame:
    """Compare selected and pooled means with per-dimension valid counts."""
    selected_means = dimension_means(selected).rename(
        columns={
            "Mean score": "Selected mean score",
            "Valid respondents": "Selected valid respondents",
        }
    )
    pooled_means = dimension_means(pooled).rename(
        columns={
            "Mean score": "Pooled mean score",
            "Valid respondents": "Pooled valid respondents",
        }
    )
    result = selected_means.merge(pooled_means, on="Dimension", validate="one_to_one")
    result["Difference in mean score"] = (
        result["Selected mean score"] - result["Pooled mean score"]
    )
    return result


def gap_insights(comparison: pd.DataFrame) -> list[str]:
    """Describe the largest observed differences with their correct direction."""
    valid = comparison.dropna(subset=["Difference in mean score"])
    if valid.empty:
        return []

    positive = valid.loc[valid["Difference in mean score"] > 0]
    negative = valid.loc[valid["Difference in mean score"] < 0]
    insights = []
    if not positive.empty:
        row = positive.loc[positive["Difference in mean score"].idxmax()]
        insights.append(
            f"The selected subgroup has a higher observed mean than the pooled "
            f"sample for **{row['Dimension']}** "
            f"(+{row['Difference in mean score']:.3f} score points)."
        )
    if not negative.empty:
        row = negative.loc[negative["Difference in mean score"].idxmin()]
        insights.append(
            f"The selected subgroup has a lower observed mean than the pooled "
            f"sample for **{row['Dimension']}** "
            f"({row['Difference in mean score']:.3f} score points)."
        )
    if not insights:
        insights.append(
            "Selected subgroup and pooled-sample means are equal across all dimensions."
        )
    return insights


def region_dimension_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize dimension means for the verified region labels only."""
    columns = ["World Bank region", "Respondents", *loader.DIMENSION_LABELS.values()]
    if "regionwb" not in df.columns:
        return pd.DataFrame(columns=columns)
    data = df.loc[df["regionwb"].isin(VERIFIED_REGION_CATEGORIES)]
    if data.empty:
        return pd.DataFrame(columns=columns)
    counts = data.groupby("regionwb").size().rename("Respondents")
    numeric_scores = data[loader.DIMENSION_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    numeric_scores["regionwb"] = data["regionwb"]
    means = numeric_scores.groupby("regionwb")[loader.DIMENSION_COLUMNS].mean()
    result = means.rename(columns=loader.DIMENSION_LABELS).join(counts).reset_index()
    return result.rename(columns={"regionwb": "World Bank region"})[columns]


INPUT_LABELS = {
    "con1": "Personal mobile phone ownership",
    "internet_use": "Recent internet use",
    "account": "Financial account ownership",
    "anydigpayment": "Digital payments",
    "con18": "Phone security protection",
    "saved": "Saving money",
    "fin24a": "Ability to find emergency funds",
    "fin24b": "Household income-loss buffer",
}


def _profile_individual():
    root = Path(__file__).resolve().parents[2]
    for folder in ("02_dimension_creation", "03_clustering"):
        path = root / "backend" / "src" / "financial_inclusion" / folder
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    return import_module("fi_individual_profiling").profile_individual


def _dimension_rows(scores: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for column in loader.DIMENSION_COLUMNS:
        value = scores.get(column)
        try:
            score = float(value) if value is not None else None
        except (TypeError, ValueError):
            score = None
        if score is not None and (not pd.notna(score) or not 0 <= score <= 1):
            score = None
        rows.append(
            {"Dimension": loader.DIMENSION_LABELS[column], "Score": score}
        )
    return rows


def _dimension_extrema(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return all tied highest and lowest available dimension scores."""
    available = [row for row in rows if row["Score"] is not None]
    if not available:
        return [], []
    highest = max(row["Score"] for row in available)
    lowest = min(row["Score"] for row in available)
    tolerance = 1e-9
    strongest = [row for row in available if abs(row["Score"] - highest) <= tolerance]
    weakest = [row for row in available if abs(row["Score"] - lowest) <= tolerance]
    return strongest, weakest


def _overall_dimension_score(rows: list[dict[str, Any]]) -> float | None:
    """Return the existing five-score mean on a display-only 0–100 scale."""
    scores = [row["Score"] for row in rows if row["Score"] is not None]
    if len(scores) != len(loader.DIMENSION_COLUMNS):
        return None
    return sum(scores) / len(scores) * 100


def _actions_for_available_scores(
    result: dict[str, Any], rows: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], float]]:
    scores = {row["Dimension"].casefold(): row["Score"] for row in rows}
    actions = result.get("explanation", {}).get("suggested_actions", [])
    selected = []
    for action in actions:
        dimension = str(action.get("dimension", "")).casefold()
        score = scores.get(dimension)
        if score is not None:
            selected.append((action, score))
    return selected


def _information_notes(entries: dict[str, Any]) -> list[str]:
    notes = []
    for key, value in entries.items():
        if value is None:
            note = "Not available"
        elif key == "fin24a" and value == 4:
            note = "Don't know"
        elif key == "fin24a" and value == 5:
            note = "Prefer not to answer"
        elif key == "fin24b" and value == 5:
            note = "Don't know"
        elif key == "fin24b" and value == 6:
            note = "Prefer not to answer"
        else:
            continue
        notes.append(f"{INPUT_LABELS[key]}: {note}")
    return notes


def build_assessment_pdf(
    result: dict[str, Any],
    entries: dict[str, Any],
    assessment_date: date,
) -> bytes:
    """Create a concise, findings-led PDF from this submitted assessment."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        KeepTogether,
        LongTable,
        Paragraph,
        SimpleDocTemplate,
        TableStyle,
    )
    import reportlab

    font_dir = Path(reportlab.__file__).resolve().parent / "fonts"
    if "AssessmentVera" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("AssessmentVera", str(font_dir / "Vera.ttf")))
        pdfmetrics.registerFont(
            TTFont("AssessmentVera-Bold", str(font_dir / "VeraBd.ttf"))
        )

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="Individual Financial Inclusion Assessment",
        author="Financial Inclusion Decision Support",
    )
    base = getSampleStyleSheet()
    body = ParagraphStyle(
        "AssessmentBody",
        parent=base["BodyText"],
        fontName="AssessmentVera",
        fontSize=9,
        leading=12,
        alignment=TA_LEFT,
        spaceAfter=5,
    )
    small = ParagraphStyle(
        "AssessmentSmall",
        parent=body,
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#465360"),
    )
    heading = ParagraphStyle(
        "AssessmentHeading",
        parent=base["Heading2"],
        fontName="AssessmentVera-Bold",
        fontSize=11,
        leading=14,
        spaceBefore=9,
        spaceAfter=4,
    )
    title = ParagraphStyle(
        "AssessmentTitle",
        parent=base["Title"],
        fontName="AssessmentVera-Bold",
        fontSize=18,
        leading=22,
        alignment=TA_LEFT,
        spaceAfter=6,
    )

    rows = _dimension_rows(result.get("dimension_scores", {}))
    available = [row for row in rows if row["Score"] is not None]
    strongest, weakest = _dimension_extrema(rows)
    overall = _overall_dimension_score(rows)
    profile = result.get("profile") if result.get("status") == "success" else None

    content = [
        Paragraph("Individual Financial Inclusion Assessment", title),
        Paragraph(f"Assessment date: {assessment_date.isoformat()}", body),
        Paragraph(
            "This report summarizes the information submitted for this assessment.",
            body,
        ),
    ]

    content.append(Paragraph("Assessment overview", heading))
    if profile:
        cluster_id = profile.get("cluster_id")
        profile_name = profile.get("profile_name") or CLUSTER_LABELS.get(
            cluster_id, "Saved inclusion profile"
        )
        content.append(
            Paragraph(
                f"<b>{escape(str(profile_name))}</b> "
                f"(Cluster {escape(str(cluster_id))})",
                body,
            )
        )
        description = profile.get("profile_description")
        if description:
            content.append(Paragraph(escape(str(description)), body))
        if overall is not None:
            content.append(
                Paragraph(f"Overall dimension score: <b>{overall:.1f} / 100</b>", body)
            )
    else:
        message = result.get(
            "message",
            "A profile was not assigned because required dimension information is unavailable.",
        )
        content.append(Paragraph(escape(str(message)), body))

    content.append(Paragraph("Dimension score summary", heading))
    table_data = [["Dimension", "Score (0 to 1)"]]
    table_data.extend(
        [
            row["Dimension"],
            f"{row['Score']:.3f}" if row["Score"] is not None else "Not available",
        ]
        for row in rows
    )
    score_table = LongTable(
        table_data,
        colWidths=[4.5 * inch, 1.6 * inch],
        repeatRows=1,
    )
    score_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "AssessmentVera-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "AssessmentVera"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF4")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#17212B")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B8C2CC")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    content.append(score_table)

    if available:
        content.append(Paragraph("Key findings", heading))
        content.append(
            Paragraph(
                "Strongest observed dimension(s): "
                + escape(", ".join(row["Dimension"] for row in strongest))
                + f" ({strongest[0]['Score']:.3f}).",
                body,
            )
        )
        content.append(
            Paragraph(
                "Lowest available dimension score(s): "
                + escape(", ".join(row["Dimension"] for row in weakest))
                + f" ({weakest[0]['Score']:.3f}). These are descriptive contrasts, not causes.",
                body,
            )
        )

    actions = _actions_for_available_scores(result, rows) if profile else []
    if actions:
        content.append(Paragraph("Recommended follow-up actions", heading))
        for action, score in actions:
            dimension = escape(str(action.get("dimension", "Dimension")))
            parts = [
                Paragraph(
                    f"<b>Priority area: {dimension}</b> - Observed score: {score:.3f} / 1",
                    body,
                ),
                Paragraph(
                    "<b>Observed Finding:</b> "
                    + escape(str(action.get("reason", "Selected from the observed dimension scores."))),
                    small,
                ),
                Paragraph(
                    "<b>Suggested follow-up:</b> "
                    + escape(str(action.get("action", "Further review is needed."))),
                    body,
                ),
            ]
            if action.get("stakeholder"):
                parts.append(
                    Paragraph(
                        "<b>Potential Stakeholders:</b> "
                        + escape(str(action["stakeholder"])),
                        small,
                    )
                )
            if action.get("monitor"):
                parts.append(
                    Paragraph(
                        "<b>Possible Monitoring Indicator:</b> "
                        + escape(str(action["monitor"])),
                        small,
                    )
                )
            content.append(KeepTogether(parts))
    elif profile:
        content.extend(
            [
                Paragraph("Recommended follow-up actions", heading),
                Paragraph("No dimension-specific action was available for this assessment.", body),
            ]
        )

    completeness = _information_notes(entries)
    completeness.extend(
        f"{row['Dimension']}: score not calculated"
        for row in rows
        if row["Score"] is None
    )
    if completeness:
        content.append(Paragraph("Information completeness", heading))
        content.extend(
            Paragraph("- " + escape(note), small) for note in dict.fromkeys(completeness)
        )

    content.append(
        Paragraph(
            "This assessment describes observed financial inclusion characteristics using the project's existing scoring and profile-assignment methodology. Findings are descriptive, do not establish causality, and should support further investigation rather than automated financial or policy decisions.",
            small,
        )
    )
    document.build(content)
    return buffer.getvalue()
