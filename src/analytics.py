"""Examination data validation and performance analytics."""

from __future__ import annotations

from typing import Iterable
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "Student_ID", "Student_Name", "Gender", "Class",
    "Academic_Year", "Term", "Examination_Type",
]
DEFAULT_SUBJECTS = [
    "Mathematics", "English", "Science", "Social_Studies", "ICT",
]
DEFAULT_THRESHOLDS = {
    "Excellent": 80,
    "Very_Good": 70,
    "Good": 60,
    "Satisfactory": 50,
    "Needs_Improvement": 40,
    "At_Risk": 0,
}


def read_examination_file(file) -> pd.DataFrame:
    if hasattr(file, "name"):
        name = str(file.name).lower()
    else:
        name = getattr(file, "filename", "").lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith(".xlsx"):
        return pd.read_excel(file, engine="openpyxl")
    raise ValueError("Unsupported file type. Upload a CSV or XLSX file.")


def validate_examination_data(
    data: pd.DataFrame,
    subject_columns: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    df = data.copy()
    subject_columns = list(subject_columns or [
        c for c in DEFAULT_SUBJECTS if c in df.columns
    ])
    issues = []

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        issues.append(f"Missing required columns: {', '.join(missing_columns)}")
    if not subject_columns:
        issues.append("No recognised subject score columns found.")

    if missing_columns:
        return df.iloc[0:0].copy(), df.copy(), {
            "valid_count": 0, "review_count": len(df),
            "missing_columns": missing_columns, "issues": issues,
        }

    duplicate_mask = df.duplicated(
        subset=["Student_ID", "Academic_Year", "Term", "Examination_Type"],
        keep=False,
    )
    invalid_score_mask = pd.Series(False, index=df.index)
    empty_mask = pd.Series(False, index=df.index)

    for subject in subject_columns:
        if subject not in df:
            continue
        numeric = pd.to_numeric(df[subject], errors="coerce")
        df[subject] = numeric
        invalid_score_mask |= numeric.notna() & ~numeric.between(0, 100)
        empty_mask |= numeric.isna()

    empty_fields = df[REQUIRED_COLUMNS].isna().any(axis=1)
    review_mask = duplicate_mask | invalid_score_mask | empty_mask | empty_fields

    valid = df.loc[~review_mask].copy()
    review = df.loc[review_mask].copy()
    for subject in subject_columns:
        if subject in df:
            df.loc[df[subject].notna() & ~df[subject].between(0, 100), subject] = np.nan

    review_reasons = []
    if duplicate_mask.any():
        review_reasons.append(f"Duplicate records: {int(duplicate_mask.sum())}")
    if invalid_score_mask.any():
        review_reasons.append(f"Invalid scores: {int(invalid_score_mask.sum())}")
    if empty_mask.any():
        review_reasons.append(f"Missing subject scores: {int(empty_mask.sum())}")
    if empty_fields.any():
        review_reasons.append(f"Empty required fields: {int(empty_fields.sum())}")

    report = {
        "valid_count": len(valid),
        "review_count": len(review),
        "duplicate_records": int(duplicate_mask.sum()),
        "invalid_scores": int(invalid_score_mask.sum()),
        "missing_subject_scores": int(empty_mask.sum()),
        "empty_required_fields": int(empty_fields.sum()),
        "issues": issues + review_reasons,
    }
    return valid, review, report


def classify_score(score: float) -> str:
    if pd.isna(score):
        return "No Result"
    if score >= 80:
        return "Excellent"
    if score >= 70:
        return "Very Good"
    if score >= 60:
        return "Good"
    if score >= 50:
        return "Satisfactory"
    if score >= 40:
        return "Needs Improvement"
    return "At Risk"


def add_analytics(
    data: pd.DataFrame,
    subject_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    df = data.copy()
    subjects = list(subject_columns or [
        c for c in DEFAULT_SUBJECTS if c in df.columns
    ])
    df["_Subject_Average"] = df[subjects].mean(axis=1, skipna=True)
    df["Average_Score"] = df["_Subject_Average"].round(2)
    df["Performance_Category"] = df["Average_Score"].apply(classify_score)
    df["Strongest_Subject"] = df[subjects].idxmax(axis=1, skipna=True)
    df["Strongest_Subject_Score"] = df[subjects].max(axis=1, skipna=True).round(2)
    df["Weakest_Subject"] = df[subjects].idxmin(axis=1, skipna=True)
    df["Weakest_Subject_Score"] = df[subjects].min(axis=1, skipna=True).round(2)
    df["Identified_Learning_Gap"] = df.apply(
        lambda r: (
            f"{str(r['Weakest_Subject']).replace('_', ' ')} "
            f"(diagnostic topic assessment needed; score {r['Weakest_Subject_Score']:.1f})"
            if pd.notna(r["Weakest_Subject_Score"]) else "No sufficient score evidence"
        ),
        axis=1,
    )
    df.drop(columns=["_Subject_Average"], inplace=True)
    return df


def subject_summary(data: pd.DataFrame) -> pd.DataFrame:
    subjects = [c for c in DEFAULT_SUBJECTS if c in data.columns]
    return pd.DataFrame({
        "Subject": [s.replace("_", " ") for s in subjects],
        "Average": [round(data[s].mean(), 2) for s in subjects],
        "Highest": [round(data[s].max(), 2) for s in subjects],
        "Lowest": [round(data[s].min(), 2) for s in subjects],
    })


def progress_tracking(data: pd.DataFrame) -> pd.DataFrame:
    if "Student_ID" not in data or "Average_Score" not in data:
        raise ValueError("Data must contain Student_ID and Average_Score.")
    term_order = {"Term 1": 1, "Term 2": 2, "Term 3": 3}
    df = data.copy()
    df["_term_order"] = df["Term"].map(term_order).fillna(0)
    records = []
    for student_id, group in df.sort_values("_term_order").groupby("Student_ID"):
        group = group.sort_values(["Academic_Year", "_term_order"])
        comparable = group[group["Average_Score"].notna()]
        if len(comparable) < 2:
            continue
        first = comparable.iloc[0]
        latest = comparable.iloc[-1]
        difference = round(latest["Average_Score"] - first["Average_Score"], 2)
        status = "Improved" if difference > 1 else "Declined" if difference < -1 else "Unchanged"
        records.append({
            "Student_ID": student_id,
            "Student_Name": latest["Student_Name"],
            "Class": latest["Class"],
            "First_Average": first["Average_Score"],
            "Latest_Average": latest["Average_Score"],
            "Change": difference,
            "Status": status,
        })
    return pd.DataFrame(records)
