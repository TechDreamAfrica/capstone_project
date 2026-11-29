"""PDF and Excel report helpers."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors


def excel_report(data: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        data.to_excel(writer, sheet_name="Student Analytics", index=False)
    return path


def student_pdf_report(student: dict, interventions: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(path), pagesize=A4)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Student Performance Report", styles["Title"]),
        Paragraph("Synthetic/Demonstration data unless a validated school dataset was uploaded.", styles["Normal"]),
        Spacer(1, 12),
    ]
    rows = [
        ["Student ID", str(student.get("Student_ID", ""))],
        ["Student Name", str(student.get("Student_Name", ""))],
        ["Class", str(student.get("Class", ""))],
        ["Average", str(student.get("Average_Score", ""))],
        ["Classification", str(student.get("Performance_Category", ""))],
        ["Strongest Subject", str(student.get("Strongest_Subject", ""))],
        ["Weakest Subject", str(student.get("Weakest_Subject", ""))],
    ]
    table = Table(rows)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(table)
    story.append(Spacer(1, 12))
    for label, key in [
        ("Learning gap", "identified_learning_gap"),
        ("Evidence", "supporting_evidence"),
        ("Recommended intervention", "recommended_intervention"),
        ("Teaching activity", "suggested_teaching_activity"),
        ("Follow-up assessment", "suggested_follow_up_assessment"),
        ("Review status", "review_status"),
    ]:
        story.append(Paragraph(f"<b>{label}:</b> {interventions.get(key, '')}", styles["Normal"]))
        story.append(Spacer(1, 6))
    doc.build(story)
    return path
