"""Integrated Loan Assessment PDF export route (combines C1, C2, C3 without modifying ML logic)."""

from __future__ import annotations

from datetime import date
from io import BytesIO
from typing import Any

from fastapi import APIRouter, Response
from pydantic import BaseModel
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

router = APIRouter(prefix="/api/integrated", tags=["integrated-assessment"])


class IntegratedReportPayload(BaseModel):
    applicant_reference: str
    applicant_name: str | None = None
    officer_name: str | None = None
    credit_risk: dict[str, Any] | None = None
    financial_inclusion: dict[str, Any] | None = None
    financial_wellbeing: dict[str, Any] | None = None
    affordability: dict[str, Any] | None = None
    cross_findings: list[dict[str, Any]] = []
    officer_observations: str = ""
    document_findings: str = ""
    decision_status: str = "Pending"
    decision_reason: str = ""


def _build_integrated_pdf(payload: IntegratedReportPayload) -> bytes:
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=40,
        bottomMargin=40,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "IntTitle",
        parent=styles["Heading1"],
        fontSize=15,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    h2_style = ParagraphStyle(
        "IntH2",
        parent=styles["Heading2"],
        fontSize=11,
        textColor=colors.HexColor("#1d4ed8"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "IntBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
    )

    story: list[Any] = [
        Paragraph("FinSight AI — Integrated Multi-Component Loan Assessment Report", title_style),
        Paragraph(
            f"<b>Case Reference:</b> {payload.applicant_reference}"
            + (f" ({payload.applicant_name})" if payload.applicant_name else "")
            + f" &nbsp;|&nbsp; <b>Date:</b> {date.today().isoformat()}"
            + (f" &nbsp;|&nbsp; <b>Officer:</b> {payload.officer_name}" if payload.officer_name else ""),
            body_style,
        ),
        Spacer(1, 6),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1")),
    ]

    # 1. Component Summary Table
    story.append(Paragraph("1. Unified Component Assessment Summary", h2_style))
    cr = payload.credit_risk
    fi = payload.financial_inclusion
    fc = payload.financial_wellbeing
    comp_rows = [
        ["Component", "Status", "Key Result", "Primary Metric"],
        [
            "Component 01 · Credit Risk",
            "Completed" if cr else "Incomplete",
            str(cr.get("riskCategory", "—")) if cr else "Not screened",
            f"Default Prob: {float(cr.get('probability', 0)) * 100:.1f}%" if cr else "—",
        ],
        [
            "Component 02 · Financial Inclusion",
            "Completed" if fi else "Incomplete",
            str(fi.get("profileName", "—")) if fi else "Not profiled",
            f"Cluster {fi.get('clusterId', '—')} · Actions: {fi.get('suggestedActionsCount', 0)}"
            if fi
            else "—",
        ],
        [
            "Component 03 · Financial Well-being",
            "Completed" if fc else "Incomplete",
            f"{fc.get('predictedClass', '—')} Band" if fc else "Not assessed",
            f"Confidence: {float(fc.get('confidence', 0)) * 100:.1f}% · Gaps: {fc.get('gapCount', 0)}"
            if fc
            else "—",
        ],
    ]
    t = Table(comp_rows, colWidths=[150, 75, 145, 160])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d4ed8")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t)

    # 2. Cross-Component Findings
    story.append(Paragraph("2. Cross-Component Intelligence & Consistency Review", h2_style))
    if not payload.cross_findings:
        story.append(Paragraph("No cross-component findings recorded yet.", body_style))
    else:
        for item in payload.cross_findings:
            story.append(
                Paragraph(
                    f"<b>[{item.get('priority', 'Info')} · {item.get('source', 'Integrated')}]</b> "
                    f"<b>{item.get('title', '')}:</b> {item.get('detail', '')}",
                    body_style,
                )
            )
            story.append(Spacer(1, 3))

    # 3. Loan Affordability
    if payload.affordability:
        aff = payload.affordability
        story.append(Paragraph("3. Loan Affordability & Repayment Capacity", h2_style))
        story.append(
            Paragraph(
                f"Estimated Monthly Installment: <b>{aff.get('monthlyInstallment', '—')}</b> | "
                f"Total Repayment: <b>{aff.get('totalRepayment', '—')}</b> | "
                f"Debt-to-Income (DTI): <b>{aff.get('dtiPercent', '—')}%</b> | "
                f"Disposable Income: <b>{aff.get('disposableIncome', '—')}</b>",
                body_style,
            )
        )

    # 4. Officer Observations & Final Human Decision
    story.append(Paragraph("4. Bank Officer Review & Final Human-Led Decision", h2_style))
    story.append(
        Paragraph(
            f"<b>Decision Status:</b> {payload.decision_status}"
            + (f" &nbsp;|&nbsp; <b>Reason:</b> {payload.decision_reason}" if payload.decision_reason else ""),
            body_style,
        )
    )
    if payload.officer_observations:
        story.append(Paragraph(f"<b>Officer Observations:</b> {payload.officer_observations}", body_style))
    if payload.document_findings:
        story.append(Paragraph(f"<b>Document Verification Findings:</b> {payload.document_findings}", body_style))

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5e1")))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "<i>Disclaimer: Component 01, Component 02, and Component 03 are independent AI decision-support "
            "modules. This integrated report assists authorized bank officers and does not automatically "
            "approve or reject any loan application.</i>",
            ParagraphStyle("Disc", parent=body_style, fontSize=8, textColor=colors.HexColor("#475569")),
        )
    )

    doc.build(story)
    return buf.getvalue()


@router.post("/export/pdf")
def export_integrated_pdf(payload: IntegratedReportPayload) -> Response:
    pdf_bytes = _build_integrated_pdf(payload)
    filename = f"Integrated_Loan_Assessment_{payload.applicant_reference}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
