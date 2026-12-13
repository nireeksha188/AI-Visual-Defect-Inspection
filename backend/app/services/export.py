"""CSV and PDF inspection report generators for VisionQC batches."""

import csv
import html
import io
import re
from datetime import datetime
from typing import Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.database.db import InspectionBatch


def sanitize_export_filename(batch_name: str, batch_id: int, ext: str) -> str:
    """Produce a safe download filename incorporating the batch name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (batch_name or "").strip()).strip("._")
    base = cleaned or f"inspection_batch_{batch_id}"
    return f"{base}.{ext.lstrip('.')}"


def _format_dt(dt: Optional[datetime]) -> str:
    if not dt:
        return "—"
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC")


def build_batch_csv(batch: InspectionBatch) -> bytes:
    """Serialize an inspection batch and all item predictions to UTF-8 CSV bytes."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)

    writer.writerow(
        [
            "Batch ID",
            "Batch Name",
            "Target Model",
            "Image Filename",
            "Prediction (OK/NG)",
            "Confidence (%)",
            "Defect Score (%)",
            "Resolution",
            "Inference Time (ms)",
            "Timestamp",
        ]
    )

    for item in batch.items:
        writer.writerow(
            [
                batch.id,
                batch.batch_name,
                batch.inspection_type,
                item.filename,
                item.prediction,
                f"{item.confidence * 100:.2f}",
                f"{item.defect_score * 100:.2f}",
                f"{item.image_width}x{item.image_height}",
                f"{item.inference_time_ms:.2f}",
                _format_dt(item.created_at or batch.created_at),
            ]
        )

    return buffer.getvalue().encode("utf-8-sig")


def build_batch_pdf(batch: InspectionBatch) -> bytes:
    """Generate a formatted VisionQC inspection summary PDF using ReportLab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"VisionQC Report - {batch.batch_name}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "VisionQCTitle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "VisionQCSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "VisionQCSection",
        parent=styles["Heading2"],
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=8,
        spaceAfter=6,
    )
    cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#1E293B"),
    )
    cell_bold_ok = ParagraphStyle(
        "CellOK",
        parent=cell_style,
        fontName="Helvetica-Bold",
        textColor=colors.HexColor("#047857"),
    )
    cell_bold_ng = ParagraphStyle(
        "CellNG",
        parent=cell_style,
        fontName="Helvetica-Bold",
        textColor=colors.HexColor("#BE123C"),
    )

    elements = []

    # Header
    elements.append(Paragraph("VisionQC — Visual Defect Inspection Report", title_style))
    elements.append(
        Paragraph(
            "AI-Based Metal Fastener Quality Control Summary (PyTorch ResNet-18)",
            subtitle_style,
        )
    )

    # Batch Metadata Table
    safe_batch_name = html.escape(batch.batch_name or "")
    safe_type = html.escape(batch.inspection_type or "")
    safe_model = html.escape(batch.model_file or "")
    safe_notes = html.escape(batch.notes) if batch.notes else "—"
    meta_rows = [
        [
            Paragraph("<b>Batch Name</b>", cell_style),
            Paragraph(f"{safe_batch_name} (ID #{batch.id})", cell_style),
            Paragraph("<b>Target Model</b>", cell_style),
            Paragraph(f"{safe_type} ({safe_model})", cell_style),
        ],
        [
            Paragraph("<b>Inspection Date</b>", cell_style),
            Paragraph(_format_dt(batch.created_at), cell_style),
            Paragraph("<b>Notes</b>", cell_style),
            Paragraph(safe_notes, cell_style),
        ],
    ]
    meta_table = Table(meta_rows, colWidths=[30 * mm, 62 * mm, 28 * mm, 58 * mm])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    elements.append(meta_table)
    elements.append(Spacer(1, 8))

    # Batch Summary Metrics
    elements.append(Paragraph("Batch Summary", section_style))
    ok_pct = (batch.ok_count / batch.total_images * 100.0) if batch.total_images else 0.0
    ng_pct = (batch.ng_count / batch.total_images * 100.0) if batch.total_images else 0.0

    summary_rows = [
        ["Total Inspected", "OK (Acceptable)", "NG (Defective)", "Overall Defect Rate"],
        [
            str(batch.total_images),
            f"{batch.ok_count} ({ok_pct:.1f}%)",
            f"{batch.ng_count} ({ng_pct:.1f}%)",
            f"{batch.defect_rate:.2f}%",
        ],
    ]
    summary_table = Table(summary_rows, colWidths=[44.5 * mm] * 4)
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 11),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BACKGROUND", (1, 1), (1, 1), colors.HexColor("#ECFDF5")),
                ("TEXTCOLOR", (1, 1), (1, 1), colors.HexColor("#047857")),
                ("BACKGROUND", (2, 1), (2, 1), colors.HexColor("#FFF1F2")),
                ("TEXTCOLOR", (2, 1), (2, 1), colors.HexColor("#BE123C")),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    elements.append(summary_table)
    elements.append(Spacer(1, 10))

    # Item Results Table
    elements.append(Paragraph("Inspected Items Breakdown", section_style))
    item_rows = [
        [
            "#",
            "Image Filename",
            "Prediction",
            "Confidence",
            "Defect Score",
            "Resolution",
            "Inference",
        ]
    ]

    for idx, item in enumerate(batch.items, start=1):
        pred_para = Paragraph(
            item.prediction,
            cell_bold_ok if item.prediction == "OK" else cell_bold_ng,
        )
        item_rows.append(
            [
                str(idx),
                Paragraph(html.escape(item.filename or ""), cell_style),
                pred_para,
                f"{item.confidence * 100:.2f}%",
                f"{item.defect_score * 100:.2f}%",
                f"{item.image_width}x{item.image_height}",
                f"{item.inference_time_ms:.1f} ms",
            ]
        )

    if len(item_rows) == 1:
        item_rows.append(["—", "No inspected items recorded.", "—", "—", "—", "—", "—"])

    items_table = Table(
        item_rows,
        colWidths=[10 * mm, 64 * mm, 22 * mm, 22 * mm, 22 * mm, 20 * mm, 18 * mm],
        repeatRows=1,
    )
    items_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("FONTSIZE", (0, 1), (-1, -1), 8.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("ALIGN", (0, 0), (0, -1), "CENTER"),
                ("ALIGN", (2, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(items_table)

    doc.build(elements)
    return buffer.getvalue()
