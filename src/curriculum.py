"""Lightweight curriculum knowledge base and retrieval."""

from __future__ import annotations

from pathlib import Path
import json
import re
import numpy as np
import pandas as pd


SAMPLE_CURRICULUM = [
    {
        "level": "JHS",
        "class": "JHS 2",
        "subject": "Mathematics",
        "strand": "Number",
        "sub_strand": "Fractions",
        "learning_objective": "Diagnostic and review of fraction concepts before claiming any curriculum standard.",
        "source_document": "Project demonstration placeholder",
        "source_url": "",
        "page": None,
        "provenance_note": "Not verified GES curriculum wording; replace with official extracted documents.",
    },
    {
        "level": "JHS",
        "class": "JHS 2",
        "subject": "English Language",
        "strand": "Language",
        "sub_strand": "Reading comprehension",
        "learning_objective": "Diagnostic reading support: identify the evidence from examination or diagnostic data before assigning a topic.",
        "source_document": "Project demonstration placeholder",
        "source_url": "",
        "page": None,
        "provenance_note": "Not verified GES curriculum wording; replace with official extracted documents.",
    },
]


class CurriculumStore:
    def __init__(self, records: list[dict] | None = None):
        self.records = records if records is not None else [dict(r) for r in SAMPLE_CURRICULUM]
        self._embedding_model = None
        self._vectors = None

    @classmethod
    def from_json(cls, path: str | Path) -> "CurriculumStore":
        path = Path(path)
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data if isinstance(data, list) else data.get("records", []))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.records, ensure_ascii=False, indent=2), encoding="utf-8")

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    @staticmethod
    def _text(record: dict) -> str:
        return " ".join(str(record.get(k, "")) for k in [
            "level", "class", "subject", "strand", "sub_strand",
            "learning_indicator", "learning_objective", "learning_activities",
        ])

    def retrieve(self, query: str, class_name: str = "", subject: str = "", top_k: int = 3) -> list[dict]:
        terms = set(re.findall(r"[a-z0-9]+", f"{query} {class_name} {subject}".lower()))
        ranked = []
        for record in self.records:
            text = self._text(record).lower()
            score = sum(1 for term in terms if term in text)
            if class_name and str(record.get("class", "")).lower() == class_name.lower():
                score += 3
            if subject and subject.lower() in str(record.get("subject", "")).lower():
                score += 3
            if score:
                ranked.append((score, record))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [record for _, record in ranked[:top_k]]


def intervention_for_student(student: dict, curriculum: CurriculumStore) -> dict:
    weak_subject = str(student.get("Weakest_Subject", "")).replace("_", " ")
    weak_score = student.get("Weakest_Subject_Score")
    weak_score_text = f"{weak_score:.1f}" if isinstance(weak_score, (float, np.floating)) else str(weak_score)
    passages = curriculum.retrieve(
        f"{weak_subject} learning gap diagnostic intervention",
        str(student.get("Class", "")),
        weak_subject,
    )
    references = [
        {
            "document": r.get("source_document", ""),
            "url": r.get("source_url", ""),
            "page": r.get("page"),
            "note": r.get("provenance_note", ""),
        }
        for r in passages
    ]
    return {
        "student_id": student.get("Student_ID"),
        "student_name": student.get("Student_Name"),
        "identified_learning_gap": student.get("Identified_Learning_Gap"),
        "supporting_evidence": f"Weakest subject: {weak_subject}; score: {weak_score_text}/100.",
        "curriculum_references": references,
        "recommended_intervention": "Diagnostic review followed by small-group remediation and a follow-up assessment.",
        "suggested_teaching_activity": "Review prerequisite skills, use worked examples, and provide supervised practice.",
        "suggested_follow_up_assessment": "A short 10-item diagnostic test after two taught sessions.",
        "explanation": "The intervention is appropriate because the subject-level score identifies a need for support, but it does not establish a specific topic weakness.",
        "review_status": "Awaiting teacher review",
    }
